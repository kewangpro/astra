"""
ErrorAnalyzer — Step 3.2 (Self-Healer).

Parses sandbox error output (stack traces, runtime exceptions) and uses the
Lead Agent's LLM to generate a corrected version of the training script.
"""
from __future__ import annotations

import os
import re
from typing import Optional

from backend.agent.inference.base import InferenceProvider, Message, GenerationConfig
from backend.config import settings
from backend.logging_config import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = """\
You are ASTRA's Self-Healer — an expert Python debugger.
You are given a training script that failed and its error output.
Analyze the error and return the complete corrected Python script.
Rules:
- Scan the ENTIRE script for ALL instances of this error class and fix them all in one pass — do not fix just the one line that appeared in the traceback.
- If the error is an ImportError or ModuleNotFoundError, add ALL missing imports at the top and check the full script for any other missing names at the same time.
- NameError for `env` is NOT a missing import. Insert these lines before the model constructor:
    _astra_gym = astragym.make("gymnasium:<PLANNED_ENV_ID>")
    env = _astra_gym.raw_env
  Never substitute CartPole, SpaceInvaders, or any other environment. Do NOT use gym.make.
- For RL scripts using stable-baselines3, the script MUST include ALL of these imports — add any that are missing:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
  Never omit these. If PPO or BaseCallback appear in the script body, they MUST be imported.
- If the error is a TypeError about unexpected keyword arguments, remove ALL invalid kwargs from every model constructor call in the script, not just the first one.
- Valid SB3 PPO kwargs: learning_rate, n_steps, batch_size, n_epochs, gamma, gae_lambda, clip_range, clip_range_vf, ent_coef, vf_coef, max_grad_norm, target_kl. Remove any others.
- For custom callback classes that extend BaseCallback: the __init__ MUST be `def __init__(self, verbose=0, **kwargs): super().__init__(verbose=verbose)`. This accepts extra kwargs safely. Do NOT pass checkpoint_freq, save_path, or check_freq to the callback constructor call — call it as `CustomCallback()` with no arguments.
- If the error is a shape mismatch or type error, fix all data handling of that type.
- If the error is a hyperparameter issue, replace ALL occurrences with safe defaults.
- Do not restructure working code.
- DO NOT use markdown code blocks (```python ... ```).
- Return ONLY the raw corrected Python script, no explanation, no preamble, no stop tokens."""

_MAX_TRACEBACK_LINES = 50   # truncate very long tracebacks


def _patch_callback_init(code: str) -> str:
    """Ensure BaseCallback subclasses have a **kwargs-accepting __init__."""
    import re
    # Replace bare `class Foo(BaseCallback):` bodies that lack __init__
    # by inserting __init__ after the class line if missing
    if "BaseCallback" not in code:
        return code
    # Fix callback constructor calls: CustomCallback(checkpoint_freq=...) -> CustomCallback()
    code = re.sub(
        r'(\w*[Cc]allback\w*)\s*\(\s*(?:check_freq|checkpoint_freq|save_path)[^)]*\)',
        r'\1()',
        code,
    )
    return code


def _extract_traceback(error_output: str) -> str:
    """Pull the last N lines of the traceback for context efficiency."""
    lines = error_output.strip().splitlines()
    return "\n".join(lines[-_MAX_TRACEBACK_LINES:])


def _ensure_rl_gym_make(code: str, env_id: str, env_kwargs_str: str = "") -> str:
    """Force AstraGym env construction after an LLM heal (legacy gym.make healed too)."""
    from backend.agent.code_generator import CodeGenerator

    return CodeGenerator._ensure_rl_gym_make(code, env_id, env_kwargs_str)

def _extract_error_type(error_output: str) -> str:
    """Return the exception class name from the traceback."""
    match = re.search(r"^(\w+(?:Error|Exception|Warning))", error_output, re.MULTILINE)
    return match.group(1) if match else "UnknownError"


class ErrorAnalyzer:
    def __init__(self, provider: InferenceProvider) -> None:
        self._provider = provider

    async def fix_script(
        self,
        script_path: str,
        error_output: str,
        iteration: int = 0,
        prior_errors: Optional[list[str]] = None,
        mission_id: Optional[str] = None,
        domain: Optional[str] = None,
        env_id: Optional[str] = None,
    ) -> str:
        """
        Generate a fixed version of the failing script.
        Writes the fix to {script_path}.fixed_{iteration}.py and returns the path.

        prior_errors: errors from previous healing attempts, so the LLM knows
                      what was already tried and can fix all issues in one pass.
        """
        try:
            with open(script_path, "r") as f:
                original_code = f.read()
        except FileNotFoundError:
            logger.error("ErrorAnalyzer: script not found: %s", script_path)
            raise

        traceback = _extract_traceback(error_output)
        error_type = _extract_error_type(error_output)

        logger.warning("ErrorAnalyzer: fixing %s after %s (iteration %d)", script_path, error_type, iteration)

        # A finetune os.execv wrapper's ModuleNotFoundError is the wrong interpreter
        # (mlx missing under python3), not a missing import. Never ask the healer to
        # add gym/PPO — that rewrite is what exhausted retries on bdd6e532.
        if error_type == "ModuleNotFoundError":
            from backend.agent.code_generator import CodeGenerator
            pinned = CodeGenerator._pin_finetune_exec_python(original_code)
            if pinned != original_code:
                logger.warning(
                    "ErrorAnalyzer: finetune wrapper used sys.executable; pinning interpreter instead of rewriting imports"
                )
                fixed_path = f"{script_path}.fixed_{iteration}.py"
                with open(fixed_path, "w") as f:
                    f.write(pinned)
                with open(script_path, "w") as f:
                    f.write(pinned)
                return fixed_path
            trainers = (
                "rft_train.py", "distill_train.py", "opd_train.py", "rlcd_train.py", "grpo_train.py",
                "dpo_train.py", "sft_train.py", "star_train.py",
            )
            if any(name in original_code for name in trainers) and "os.execv" in original_code:
                raise RuntimeError(
                    "finetune wrapper ModuleNotFoundError is an interpreter problem; "
                    "refusing to rewrite the os.execv script"
                )
            # Facade path: astrarl/astratune.make(..., use_execv=True) — never rewrite
            # into SB3/gym scripts on ModuleNotFoundError (wrong interpreter / path).
            if (
                ("astrarl.make" in original_code or "astratune.make" in original_code)
                and "use_execv" in original_code
            ):
                raise RuntimeError(
                    "astrarl/astratune facade ModuleNotFoundError is an interpreter/path "
                    "problem; refusing to rewrite the known-good facade wrapper"
                )

        prior_context = ""
        if prior_errors:
            summaries = "\n".join(
                f"Attempt {i+1}: {_extract_error_type(e)} — {_extract_traceback(e).splitlines()[-1]}"
                for i, e in enumerate(prior_errors)
            )
            prior_context = (
                f"\nPrevious fix attempts also failed with these errors "
                f"(fix all of them in this pass):\n{summaries}\n"
            )

        env_rule = ""
        if env_id:
            env_rule = (
                f"\nThe planned environment is {env_id}. "
                f'The script MUST contain:\n'
                f'  _astra_gym = astragym.make("gymnasium:{env_id}")\n'
                f'  env = _astra_gym.raw_env\n'
                "Do not use gym.make or any other env_id.\n"
            )
        user_prompt = (
            f"The following Python training script raised a {error_type}:\n\n"
            f"=== SCRIPT ===\n{original_code}\n\n"
            f"=== CURRENT ERROR ===\n{traceback}\n"
            f"{prior_context}{env_rule}\n"
            "Scan the entire script and fix ALL instances of these error classes. "
            "Return the complete corrected script."
        )

        messages = [
            Message(role="system", content=_SYSTEM_PROMPT),
            Message(role="user", content=user_prompt),
        ]

        fixed_code = await self._provider.generate(
            messages, GenerationConfig(max_tokens=4096, temperature=0.05)
        )
        fixed_code = self._strip_fences(fixed_code)
        if env_id:
            fixed_code = _ensure_rl_gym_make(fixed_code, env_id)
            from backend.agent.code_generator import CodeGenerator
            fixed_code = CodeGenerator._patch_rl_imports(fixed_code)
        fixed_code = self._patch_missing_imports(fixed_code)

        import ast
        is_valid = True
        try:
            ast.parse(fixed_code)
        except Exception:
            is_valid = False

        is_sft = "sft" in script_path.lower() or "sft" in str(domain).lower() or "SFTTrainer" in original_code or "SFT" in original_code
        if is_sft:
            logger.warning("ErrorAnalyzer: SFT script error detected; resetting to canonical SFT runner")
            if settings.sandbox_host:
                from backend.agent.code_generator import (
                    _SFT_REMOTE_WRAPPER,
                    _resolve_astra_pkg_root,
                )
                fixed_code = _SFT_REMOTE_WRAPPER.format(
                    mission_id=mission_id or "sft_mission",
                    finetune_dir="/Users/kewang/finetune",
                    use_case="",
                    python_bin="/Users/kewang/finetune-env/bin/python",
                    astra_pkg_root=_resolve_astra_pkg_root(),
                    checkpoint_dir=f"/Users/kewang/finetune/adapters/astra_{mission_id[:8]}_iter{iteration}" if mission_id else "/Users/kewang/finetune/adapters/astra_sft_iter0",
                    base_model="mlx-community/Llama-3.2-1B-Instruct-4bit",
                    dataset_path="data/datasets/train.jsonl",
                    val_split=0.1,
                    val_batches=25,
                    max_seq_length=2048,
                    num_layers=16,
                    lora_rank=16,
                    lora_dropout=0.05,
                    lora_scale=20.0,
                    batch_size=2,
                    grad_accumulation_steps=1,
                    grad_checkpoint=False,
                    learning_rate=0.00005,
                    lr_schedule="none",
                    warmup_steps=0,
                    iters=300,
                    steps_per_eval=50,
                    steps_per_report=10,
                    save_every=50,
                    preserve_reasoning=True,
                    mask_prompt=True,
                    resume_adapter_kwarg="",
                )
            else:
                from backend.agent.code_generator import _CANONICAL_SFT_RUNNER
                fixed_code = _CANONICAL_SFT_RUNNER.format(
                    mission_id=mission_id or "sft_mission",
                    api_url=f"http://127.0.0.1:{settings.api_port}",
                    base_model="meta-llama/Llama-3.1-8B",
                    dataset_path="data/datasets/train.jsonl",
                    val_split=0.1,
                    max_seq_length=4096,
                    preserve_reasoning=True,
                    lora_r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    batch_size=4,
                    learning_rate=0.0002,
                    num_epochs=3,
                    save_steps=200,
                    eval_steps=50,
                    target_metric="{}",
                )

        fixed_path = f"{script_path}.fixed_{iteration}.py"
        with open(fixed_path, "w") as f:
            f.write(fixed_code)
        # Also overwrite the canonical train.py so the next sandbox run uses the fix
        with open(script_path, "w") as f:
            f.write(fixed_code)

        logger.info("ErrorAnalyzer: fix written to %s (and %s)", fixed_path, script_path)

        # Store lesson in vector memory so future code generation avoids this error
        self._store_lesson(error_type, traceback, mission_id, domain)

        return fixed_path

    @staticmethod
    def _patch_missing_imports(code: str) -> str:
        """Deterministically inject imports that the LLM forgot but the script uses."""
        import re as _re
        # Replace `import stable_baselines3 as sb3` + `sb3.XXX` with direct imports
        if "import stable_baselines3 as sb3" in code:
            code = _re.sub(r'\bsb3\.(PPO|SAC|A2C|DQN|TD3)\b', r'\1', code)
            code = _re.sub(r'^\s*import stable_baselines3 as sb3\s*\n?', '', code, flags=_re.MULTILINE)

        # Re-split after any string-level substitution above
        lines = code.splitlines()
        # Find the last existing import line to insert after it
        last_import_idx = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("import ") or stripped.startswith("from "):
                last_import_idx = i

        import_lines = "\n".join(l for l in lines if l.strip().startswith(("import ", "from ")))
        to_inject = []
        for algo in ("PPO", "SAC", "A2C", "DQN", "TD3"):
            if algo in code and f"from stable_baselines3 import {algo}" not in import_lines:
                to_inject.append(f"from stable_baselines3 import {algo}")
        if "BaseCallback" in code and "from stable_baselines3.common.callbacks import BaseCallback" not in import_lines:
            to_inject.append("from stable_baselines3.common.callbacks import BaseCallback")
        if "CheckpointCallback" in code and "CheckpointCallback" not in import_lines:
            to_inject.append("from stable_baselines3.common.callbacks import CheckpointCallback")

        if to_inject:
            insert_at = last_import_idx + 1
            for i, imp in enumerate(to_inject):
                lines.insert(insert_at + i, imp)
            logger.info("ErrorAnalyzer: patched missing imports: %s", to_inject)
            code = "\n".join(lines)
        # Fix callback class that has _on_step but doesn't extend BaseCallback
        import re
        code = re.sub(r'(class\s+\w*[Cc]allback\w*)\s*:', r'\1(BaseCallback):', code)
        if "def __init__(self):" in code and "(BaseCallback)" in code:
            code = code.replace(
                "def __init__(self):",
                "def __init__(self, verbose=0, **kwargs):\n        super().__init__(verbose=verbose)",
            )
        return _patch_callback_init(code)

    def _store_lesson(
        self,
        error_type: str,
        traceback: str,
        mission_id: Optional[str],
        domain: Optional[str],
    ) -> None:
        try:
            import uuid
            from backend.services import vector_memory
            last_line = traceback.strip().splitlines()[-1] if traceback else ""
            lesson = (
                f"Code generation error ({error_type}): {last_line}. "
                f"Fix: scan entire script for all instances of this error class and remove/correct them all."
            )
            vector_memory.add_lesson(
                f"codegen-{error_type}-{uuid.uuid4().hex[:8]}",
                lesson,
                run_id=mission_id or "unknown",
                domain=domain or "code_generation",
                extra={"error_type": error_type, "source": "error_analyzer"},
            )
        except Exception as exc:
            logger.debug("ErrorAnalyzer: could not store lesson: %s", exc)

    @staticmethod
    def _strip_fences(text: str) -> str:
        import re
        # Remove common LLM artifacts
        text = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", text)
        # Remove lines that are purely markdown fences or artifacts
        lines = []
        for line in text.splitlines():
            clean_line = line.strip()
            if clean_line.startswith("```"):
                continue
            lines.append(line)
        return "\n".join(lines).strip()
