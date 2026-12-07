# Self weight-space programming

Can a post-trained Gemma write a program that improves a frozen copy of itself on a new task? We call the program author the surgeon and the edited model the patient. We score the patient on examples hidden from the program and check interference on unrelated tasks.

Start with the [experiment index](experiments/README.md). Each entry explains its own data, evaluation and limitations. Scores across different protocols are not directly comparable.

The original Modal scripts and reports remain here. The SDK defines a budgeted environment, primitives contains analytical edits and interpreters, and tasks contains episode builders and [dataset notes](tasks/DATASETS.md). Experiments may reuse these modules or implement a different approach independently.
