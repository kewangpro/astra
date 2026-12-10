# Train-ops scripts

Helpers for decision JSONL / RLCD A-B checks. Astra is the training center;
products supply the UseCasePlugin and workspace data.

```bash
python -m astrarl.cli <grpo|grpo_generic|agrpo|opd> --use-case <module> --workspace …
python -m astratune.cli <sft|dpo|distill|rft|star|rlcd> --use-case <module> --workspace …
python -m astrapretrain.cli <cpt|rpt> [--use-case <module>] --workspace …
```
