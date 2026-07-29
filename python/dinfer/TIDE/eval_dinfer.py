'''
Code adapted from https://github.com/inclusionAI/dInfer
This file is inspired by the code from https://github.com/NVlabs/Fast-dLLM
'''
import torch
import random
import torch.nn.functional as F
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import Dataset
from tqdm import tqdm, trange
import random
import numpy as np
import json
import time
import datasets
import json
import time
import datasets
import os
from transformers import AutoTokenizer, AutoConfig
import torch.multiprocessing as mp
from multiprocessing import Process
from lm_eval.api.model import LM
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.registry import register_model
from model.modeling_llada2_moe import LLaDA2MoeModelLM
from dataclasses import dataclass

try:
    from threadpoolctl import threadpool_info
except ImportError:
    threadpool_info = None

datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
datasets.config.DOWNLOAD_TIMEOUT = 180 
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

bucket_size = 32
used_buckets = []


@dataclass
class EvalConfig:
    model_name: str = ''
    batch_size: int = 1
    gen_len: int = 1024
    block_length: int = 64
    threshold: float = 0.9
    use_tp: bool = False
    save_path: str = ''
    config: int = 0
    port_offset: int = 0
    all_input_ids = None
    padded_gen_lens = None
    use_shift: bool = False
    save_dir: str = './res'
    save_samples: bool = False
    speed_path: str = ''


def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

@register_model("dInfer_eval")
class DInferEvalHarness(LM):
    def __init__(
        self,
        model_path='',
        device="cuda",
        max_length=4096,
        batch_size=1,
        mc_num=128,
        is_check_greedy=True,
        gen_length=1024,
        block_length=32,
        save_dir=None,
        show_speed=False,
        threshold: float=0.9,
        use_shift = False,
        save_samples = False,
        eos_early_stop = False,
        collect_stats = False,
        max_gpu_experts_per_layer = 128,
        jump_steps = 1,
        expert_devices = None,
        temperature = 0.0,
        do_sample = True,
        **kwargs
    ):

        super().__init__()
        
        self.model_path = model_path
        self.mc_num = mc_num
        self.batch_size = int(batch_size)
        assert mc_num % self.batch_size == 0
        self.sampling_eps = 0.
        self.max_length = max_length
        self.is_check_greedy = is_check_greedy
        self.gen_length = gen_length
        self.block_length = block_length
        self.save_dir = save_dir
        self.show_speed = show_speed
        self.threshold = threshold
        self.kwargs = kwargs
        self.use_shift = use_shift
        self.save_samples = save_samples
        self.eos_early_stop = eos_early_stop
        self.do_sample = do_sample
        self.temperature = temperature
        self.collect_stats = collect_stats
        self.max_gpu_experts_per_layer = int(max_gpu_experts_per_layer)
        self.jump_steps = int(jump_steps)
        self.expert_devices = expert_devices

        self.mask_id = 156895
        self.eos_id = 156892
        
        self.device= torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        # load model
        self.model = LLaDA2MoeModelLM.from_pretrained(model_path, dtype="bfloat16", config=config).eval()
        # self.model = self.model.to(self.device)
        self.offload_info = self.model.enable_predictive_expert_offload(
            max_gpu_experts_per_layer=self.max_gpu_experts_per_layer,
            collect_stats=collect_stats,
            jump_steps=self.jump_steps,
            expert_devices=self.expert_devices,
        )
        self.threadpool_info = threadpool_info() if threadpool_info is not None else []
        print(self.offload_info)
        print({"threadpool_info": self.threadpool_info})


    @property
    def rank(self):
        return self._rank
    
    @property
    def world_size(self):
        return self._world_size
    
    @property
    def tokenizer_name(self) -> str:
        return self.model_path
    
    def apply_chat_template(self, chat_history, **kwargs) -> str:
        if "tokenize" not in kwargs:
            kwargs["tokenize"] = False
        return self.tokenizer.apply_chat_template(chat_history, **kwargs)

    def _forward_process(self, batch, prompt_index):
        b, l = batch.shape

        target_len = (l - prompt_index.sum()).item()
        k = torch.randint(1, target_len + 1, (), device=batch.device)

        x = torch.round(torch.linspace(float(k), k + (b - 1) * (target_len / b), steps=b, device=batch.device)).long()
        x = ((x - 1) % target_len) + 1
        assert x.min() >= 1 and x.max() <= target_len

        indices = torch.arange(target_len, device=batch.device).repeat(b, 1)
        is_mask = indices < x.unsqueeze(1)

        for i in range(b):
            is_mask[i] = is_mask[i][torch.randperm(target_len)]

        is_mask = torch.cat((torch.zeros(b, prompt_index.sum(), dtype=torch.bool, device=batch.device), is_mask), dim=1)

        noisy_batch = torch.where(is_mask, self.mask_id, batch)

        return noisy_batch, (x / target_len).unsqueeze(1).repeat(1, l)

    @torch.no_grad()
    def get_logits(self, batch, prompt_index):
        if self.cfg > 0.:
            assert len(prompt_index) == batch.shape[1]
            prompt_index = prompt_index.unsqueeze(0).repeat(batch.shape[0], 1)
            un_batch = batch.clone()
            un_batch[prompt_index] = self.mask_id
            batch = torch.cat([batch, un_batch])

        logits = self.model(batch).logits

        if self.cfg > 0.:
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (self.cfg + 1) * (logits - un_logits)
        return logits[:, :batch.shape[1]]

    @torch.no_grad()
    def get_loglikelihood(self, prefix, target):
        seq = torch.concatenate([prefix, target])[None, :]
        seq = seq.repeat((self.batch_size, 1)).to(self.device)

        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)

        loss_acc = []
        for _ in range(self.mc_num // self.batch_size):
            perturbed_seq, p_mask = self._forward_process(seq, prompt_index)

            mask_indices = perturbed_seq == self.mask_id

            logits = self.get_logits(perturbed_seq, prompt_index)

            loss = F.cross_entropy(logits[mask_indices], seq[mask_indices], reduction='none') / p_mask[mask_indices]
            loss = loss.sum() / self.batch_size
            loss_acc.append(loss.item())

        return - sum(loss_acc) / len(loss_acc)

    @torch.no_grad()
    def suffix_greedy_prediction(self, prefix, target):
        if not self.is_check_greedy:
            return False

        seq = torch.full((1, len(prefix) + len(target)), self.mask_id, device=self.device)
        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)
        prefix, target = prefix.to(self.device), target.to(self.device)
        seq[0, :len(prefix)] = prefix

        for i in range(len(target)):
            mask_index = (seq == self.mask_id)
            logits = self.get_logits(seq, prompt_index)[mask_index]
            x0 = torch.argmax(logits, dim=-1)

            p = torch.softmax(logits.to(torch.float32), dim=-1)
            confidence = torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)).squeeze(dim=-1)
            _, index = torch.sort(confidence, descending=True)
            x0[index[1:]] = self.mask_id
            seq[mask_index] = x0.clone()
        correct = target == seq[0, len(prefix):]
        correct = torch.all(correct)
        return correct

    def _encode_pair(self, context, continuation):
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = self.tokenizer(context + continuation)["input_ids"]
        context_enc = self.tokenizer(context)["input_ids"]

        context_enc_len = len(context_enc)
        continuation_enc = whole_enc[context_enc_len:]

        return context_enc, continuation_enc

    def loglikelihood(self, requests):
        def _tokenize(e):
            prefix, target = self._encode_pair(e["prefix"], e["target"])
            return {
                "prefix_text": e["prefix"],
                "target_text": e["target"],
                "prefix": prefix,
                "target": target,
            }

        ds = []
        ds = [{"prefix": req.args[0], "target": req.args[1]} for req in requests]
        ds = Dataset.from_list(ds)
        ds = ds.map(_tokenize)
        ds = ds.with_format("torch")
        prompt_len = [len(x["prefix"]) + len(x["target"]) for x in ds]

        assert max(prompt_len) <= 4096

        out = []
        with torch.no_grad():
            for elem in tqdm(ds, desc="Computing likelihood..."):
                prefix = elem["prefix"]
                target = elem["target"]

                ll = self.get_loglikelihood(prefix, target)

                is_target_greedy_dec = self.suffix_greedy_prediction(prefix, target)

                out.append((ll, 1.0 if is_target_greedy_dec else 0.0))
        torch.cuda.empty_cache()
        return out

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError
    
    
    def generate_until(self, requests):
        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)
            self.save_path = os.path.join(self.save_dir, f'rank_{self.rank}.jsonl')
            print(f"save_path: {self.save_path}")
            self.speed_path = os.path.join(self.save_dir, f'results.txt')
            with open(os.path.join(self.save_dir, "threadpool_info.json"), "w", encoding="utf-8") as file:
                json.dump(self.threadpool_info, file, ensure_ascii=False, indent=2)
            if self.save_samples:
                with open(self.save_path, "w", encoding="utf-8") as file:
                    file.write("")
        

        def get_bucket_length(length):
            bucket_length = bucket_size*(length//bucket_size)
            if bucket_length not in used_buckets:
                used_buckets.append(bucket_length)
            return bucket_length

        def load_inputs(prompts, tokenizer):
            all_input_ids = []
            for id, prompt in enumerate(prompts):
                input_ids = tokenizer(prompt.args[0])['input_ids']
                input_ids = torch.tensor(input_ids).unsqueeze(0)
                all_input_ids.append(input_ids)
            return all_input_ids

        def cal_bucket_len(gen_len, all_input_ids):
            max_prompt_length = 0
            padded_gen_lens = []

            for i in range(len(all_input_ids)):
                input_ids = all_input_ids[i]
                if input_ids.shape[1] > max_prompt_length:
                    max_prompt_length = input_ids.shape[1]
                padded_length = get_bucket_length(input_ids.shape[1]+gen_len)
                padded_gen_lens.append(padded_length - input_ids.shape[1])
            return padded_gen_lens


        all_input_ids = load_inputs(requests, self.tokenizer)
        padded_gen_lens = cal_bucket_len(self.gen_length, all_input_ids)
        
        answers = []
        outputs = []
        tpss = []
        total_token = 0
        token_numbers = []
        total_stats = []
        raw_step_stats = []
        total_time = 0

        def safe_div(numerator, denominator):
            return numerator / denominator if denominator else 0

        def summarize_stats(stats, token_count, elapsed_s):
            sum_stats = {}
            layer_sum_stats = {}
            for step in stats:
                offload_stats = step.get("offload_stats", {})
                for key, value in offload_stats.items():
                    sum_stats[key] = sum_stats.get(key, 0) + value
                for layer_idx, layer_stats in step.get("offload_stats_by_layer", {}).items():
                    layer_key = str(layer_idx)
                    layer_bucket = layer_sum_stats.setdefault(layer_key, {})
                    for key, value in layer_stats.items():
                        layer_bucket[key] = layer_bucket.get(key, 0) + value
                sum_stats["transferred_tokens"] = sum_stats.get("transferred_tokens", 0) + step.get("transferred_tokens", 0)
                sum_stats["elapsed_ms"] = sum_stats.get("elapsed_ms", 0) + step.get("elapsed_ms", 0)

            token_expert_total = sum_stats.get("gpu_tokens", 0) + sum_stats.get("cpu_tokens", 0)
            step_count = len(stats)
            num_layers = max(1, len(layer_sum_stats) or self.offload_info.get("num_sparse_moe_layers", 1))
            migration_total = (
                sum_stats.get("experts_move_time", 0)
                + sum_stats.get("cpu_tokens_move_time", 0)
                + sum_stats.get("gpu_tokens_move_time", 0)
            )

            per_layer_metrics = {}
            for layer_idx, layer_stats in layer_sum_stats.items():
                layer_token_total = layer_stats.get("gpu_tokens", 0) + layer_stats.get("cpu_tokens", 0)
                layer_migration_total = (
                    layer_stats.get("experts_move_time", 0)
                    + layer_stats.get("cpu_tokens_move_time", 0)
                    + layer_stats.get("gpu_tokens_move_time", 0)
                )
                layer_metric = dict(layer_stats)
                layer_metric.update({
                    "miss_rate": safe_div(layer_stats.get("cpu_tokens", 0), layer_token_total),
                    "hit_rate": safe_div(layer_stats.get("gpu_tokens", 0), layer_token_total),
                    "migration_total_time_s": layer_migration_total,
                    "avg_cpu_compute_time_s_per_step": safe_div(layer_stats.get("cpu_compute_time", 0), step_count),
                    "avg_migration_time_s_per_step": safe_div(layer_migration_total, step_count),
                })
                per_layer_metrics[layer_idx] = layer_metric

            cpu_compute_time_s = sum_stats.get("cpu_compute_time", 0)
            gpu_compute_time_s = sum_stats.get("gpu_compute_time", 0)
            expert_migration_time_s = sum_stats.get("experts_move_time", 0)
            activation_transfer_time_s = sum_stats.get("cpu_tokens_move_time", 0) + sum_stats.get("gpu_tokens_move_time", 0)
            avg_cpu_per_layer_step = safe_div(cpu_compute_time_s, step_count * num_layers)
            avg_migration_per_layer_step = safe_div(migration_total, step_count * num_layers)

            return {
                "sample_count": 1,
                "total_generated_tokens": token_count,
                "total_time_s": elapsed_s,
                "throughput_tokens_per_s": safe_div(token_count, elapsed_s),
                "avg_sample_latency_s": elapsed_s,
                "avg_step_latency_ms": safe_div(sum_stats.get("elapsed_ms", 0), step_count),
                "miss_rate": safe_div(sum_stats.get("cpu_tokens", 0), token_expert_total),
                "hit_rate": safe_div(sum_stats.get("gpu_tokens", 0), token_expert_total),
                "cpu_compute_time_s": cpu_compute_time_s,
                "gpu_compute_time_s": gpu_compute_time_s,
                "expert_migration_time_s": expert_migration_time_s,
                "activation_transfer_time_s": activation_transfer_time_s,
                "migration_total_time_s": migration_total,
                "cpu_latency_s": cpu_compute_time_s,
                "migration_latency_s": migration_total,
                "avg_cpu_compute_time_s_per_layer_step": avg_cpu_per_layer_step,
                "avg_migration_time_s_per_layer_step": avg_migration_per_layer_step,
                "avg_cpu_latency_s_per_layer_step": avg_cpu_per_layer_step,
                "avg_migration_latency_s_per_layer_step": avg_migration_per_layer_step,
                "promotions": sum_stats.get("promotions", 0),
                "demotions": sum_stats.get("demotions", 0),
                "gpu_tokens": sum_stats.get("gpu_tokens", 0),
                "cpu_tokens": sum_stats.get("cpu_tokens", 0),
                "gpu_calls": sum_stats.get("gpu_calls", 0),
                "cpu_calls": sum_stats.get("cpu_calls", 0),
                "transferred_tokens": sum_stats.get("transferred_tokens", 0),
                "step_count": step_count,
                "num_sparse_moe_layers": num_layers,
                "per_layer": per_layer_metrics,
            }

        for i, req in enumerate(tqdm(requests, desc="Generating...")):
            input_ids = all_input_ids[i]
            padded_gen_len = padded_gen_lens[i]
            inner_start = time.perf_counter()
            input_ids = input_ids.to(self.device)
            out, stats = self.model.generate(
                input_ids,
                gen_length=padded_gen_len,
                block_length=self.block_length,
                threshold=self.threshold,
                eos_early_stop=self.eos_early_stop,
                temperature=self.temperature,
                do_sample=self.do_sample,
            )
            inner_stop = time.perf_counter()
            sample_time = inner_stop - inner_start
            total_time += sample_time
            outputs.append(out)
            answer = (self.tokenizer.decode(out[0], skip_special_tokens=True))
            answers.append(answer)
            token_number = out.numel()
            token_numbers.append(token_number)
            tps = token_number/sample_time
            tpss.append(tps)
            total_token += token_number
            raw_step_stats.extend(stats)

            if self.save_samples and self.save_dir is not None:
                sample_metrics = summarize_stats(stats, token_number, sample_time)
                sample_record = {
                    "rank": self.rank,
                    "sample_index": i,
                    "doc_id": getattr(req, "doc_id", None),
                    "prompt": req.args[0],
                    "generated_text": answer,
                    "token_number": token_number,
                    "sample_time_s": sample_time,
                    "tokens_per_second": tps,
                    "step_count": len(stats),
                    "metrics": sample_metrics,
                }
                with open(self.save_path, "a", encoding="utf-8") as file:
                    file.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
                    file.flush()

            # stats
            total_stats.append({
                "demotions": [step["offload_stats"]["demotions"] for step in stats],
                "promotions": [step["offload_stats"]["promotions"] for step in stats],
                "cpu_tokens": [step["offload_stats"]["cpu_tokens"] for step in stats],
                "gpu_tokens": [step["offload_stats"]["gpu_tokens"] for step in stats],
                "cpu_calls": [step["offload_stats"]["cpu_calls"] for step in stats],
                "gpu_calls": [step["offload_stats"]["gpu_calls"] for step in stats],
                "gpu_compute_time": [step["offload_stats"]["gpu_compute_time"] for step in stats],
                "cpu_compute_time": [step["offload_stats"]["cpu_compute_time"] for step in stats],
                "gpu_tokens_move_time": [step["offload_stats"]["gpu_tokens_move_time"] for step in stats],
                "cpu_tokens_move_time": [step["offload_stats"]["cpu_tokens_move_time"] for step in stats],
                "experts_move_time": [step["offload_stats"]["experts_move_time"] for step in stats],
                "transferred_tokens": [step["transferred_tokens"] for step in stats],
                "elapsed_ms": [step["elapsed_ms"] for step in stats],
                "step_count": [len(stats)],
            })

        sum_stats = {}
        layer_sum_stats = {}
        if total_stats:
            for req_stats in total_stats:
                for key, value in req_stats.items():
                    sum_stats[key] = sum_stats.get(key, 0) + sum(value)
            for step in raw_step_stats:
                for layer_idx, layer_stats in step.get("offload_stats_by_layer", {}).items():
                    layer_key = str(layer_idx)
                    layer_bucket = layer_sum_stats.setdefault(layer_key, {})
                    for key, value in layer_stats.items():
                        layer_bucket[key] = layer_bucket.get(key, 0) + value

        token_expert_total = sum_stats.get("gpu_tokens", 0) + sum_stats.get("cpu_tokens", 0)
        step_count = sum_stats.get("step_count", 0)
        num_layers = max(1, len(layer_sum_stats) or self.offload_info.get("num_sparse_moe_layers", 1))
        migration_total = (
            sum_stats.get("experts_move_time", 0)
            + sum_stats.get("cpu_tokens_move_time", 0)
            + sum_stats.get("gpu_tokens_move_time", 0)
        )

        per_layer_metrics = {}
        for layer_idx, layer_stats in layer_sum_stats.items():
            layer_token_total = layer_stats.get("gpu_tokens", 0) + layer_stats.get("cpu_tokens", 0)
            layer_migration_total = (
                layer_stats.get("experts_move_time", 0)
                + layer_stats.get("cpu_tokens_move_time", 0)
                + layer_stats.get("gpu_tokens_move_time", 0)
            )
            layer_metric = dict(layer_stats)
            layer_metric.update({
                "miss_rate": safe_div(layer_stats.get("cpu_tokens", 0), layer_token_total),
                "hit_rate": safe_div(layer_stats.get("gpu_tokens", 0), layer_token_total),
                "migration_total_time_s": layer_migration_total,
                "avg_cpu_compute_time_s_per_step": safe_div(layer_stats.get("cpu_compute_time", 0), step_count),
                "avg_migration_time_s_per_step": safe_div(layer_migration_total, step_count),
            })
            per_layer_metrics[layer_idx] = layer_metric

        tide_metrics = {
            "model_path": self.model_path,
            "max_gpu_experts_per_layer": self.max_gpu_experts_per_layer,
            "jump_steps_tau": self.jump_steps,
            "block_length": self.block_length,
            "threshold": self.threshold,
            "sample_count": len(token_numbers),
            "total_generated_tokens": total_token,
            "total_time_s": total_time,
            "throughput_tokens_per_s": safe_div(total_token, total_time),
            "avg_sample_latency_s": safe_div(total_time, len(token_numbers)),
            "avg_step_latency_ms": safe_div(sum_stats.get("elapsed_ms", 0), step_count),
            "miss_rate": safe_div(sum_stats.get("cpu_tokens", 0), token_expert_total),
            "hit_rate": safe_div(sum_stats.get("gpu_tokens", 0), token_expert_total),
            "cpu_compute_time_s": sum_stats.get("cpu_compute_time", 0),
            "gpu_compute_time_s": sum_stats.get("gpu_compute_time", 0),
            "expert_migration_time_s": sum_stats.get("experts_move_time", 0),
            "activation_transfer_time_s": sum_stats.get("cpu_tokens_move_time", 0) + sum_stats.get("gpu_tokens_move_time", 0),
            "migration_total_time_s": migration_total,
            "cpu_latency_s": sum_stats.get("cpu_compute_time", 0),
            "migration_latency_s": migration_total,
            "avg_cpu_compute_time_s_per_layer_step": safe_div(sum_stats.get("cpu_compute_time", 0), step_count * num_layers),
            "avg_migration_time_s_per_layer_step": safe_div(migration_total, step_count * num_layers),
            "avg_cpu_latency_s_per_layer_step": safe_div(sum_stats.get("cpu_compute_time", 0), step_count * num_layers),
            "avg_migration_latency_s_per_layer_step": safe_div(migration_total, step_count * num_layers),
            "promotions": sum_stats.get("promotions", 0),
            "demotions": sum_stats.get("demotions", 0),
            "gpu_tokens": sum_stats.get("gpu_tokens", 0),
            "cpu_tokens": sum_stats.get("cpu_tokens", 0),
            "gpu_calls": sum_stats.get("gpu_calls", 0),
            "cpu_calls": sum_stats.get("cpu_calls", 0),
            "transferred_tokens": sum_stats.get("transferred_tokens", 0),
            "step_count": step_count,
            "num_sparse_moe_layers": num_layers,
            "offload_info": self.offload_info,
            "threadpool_info": self.threadpool_info,
            "per_layer": per_layer_metrics,
        }

        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)
            with open(os.path.join(self.save_dir, "tide_metrics.json"), "w", encoding="utf-8") as file:
                json.dump(tide_metrics, file, ensure_ascii=False, indent=2)

        if total_stats:
            print(
                f"transferred_tokens={sum_stats['transferred_tokens']}|"
                f"elapsed_ms={sum_stats['elapsed_ms']}|"
                f"hit_ratio={tide_metrics['hit_rate']}|"
                f"miss_rate={tide_metrics['miss_rate']}|"
                f"gpu_tokens_per_call={safe_div(sum_stats['gpu_tokens'], sum_stats['gpu_calls'])}|"
                f"cpu_tokens_per_call={safe_div(sum_stats['cpu_tokens'], sum_stats['cpu_calls'])}|"
                f"promotion_utilization={safe_div(sum_stats['gpu_tokens'], sum_stats['promotions'])}|"
                f"gpu_compute_time={safe_div(sum_stats['gpu_compute_time'], sum_stats['step_count'])}|"
                f"cpu_compute_time={safe_div(sum_stats['cpu_compute_time'], sum_stats['step_count'])}|"
                f"cpu_tokens_move_time={safe_div(sum_stats['cpu_tokens_move_time'], sum_stats['step_count'])}|"
                f"experts_move_time={safe_div(sum_stats['experts_move_time'], sum_stats['step_count'])}|"
                f"promotions={safe_div(sum_stats['promotions'], sum_stats['step_count'])}|"
                f"cpu_tokens={safe_div(sum_stats['cpu_tokens'], sum_stats['step_count'])}|"
            )

        print(f'Time: {total_time}, TPS: {np.mean(tpss)}, {total_token=}, step_count: {step_count}, step/sec: {safe_div(step_count, total_time)}')

        if self.show_speed and self.save_dir is not None:
            with open (self.save_dir+f'/rank{self.rank}_results.jsonl', 'w', encoding='utf-8') as file:
                data={'rank':f'rank{self.rank}',
                    'tokens per second': np.mean(tpss),
                    'average generated length': total_token / len(all_input_ids)
                    }
                file.write(json.dumps(data, ensure_ascii=False) + '\n')
        return answers


if __name__ == "__main__":
    set_seed(1234)
    cli_evaluate()
