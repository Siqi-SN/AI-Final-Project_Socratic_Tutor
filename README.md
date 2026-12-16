# Fine-Tuning Socratic AI Tutors: Full Fine-Tuning vs. LoRA vs. QLoRA

**Balancing Computational Efficiency and Pedagogical Performance: A Comparative Study of Fine-Tuning Methods for Socratic AI Tutors**

🎥 **Project Presentation:** [Watch the presentation video here](https://drive.google.com/file/d/1E61FlIpr7y_niW_1BVbrvPtM2U5kATyR/view?usp=sharing)

## Setup and execution instructions 

The code for this project can be found in the file AI_Final_Project_Socratic_Tutor.ipynb. 
**Setup:** 
Open the notebook in Google Colab and choose Runtime → Change runtime type → T4 GPU.
Make sure your Google Drive has some free space. Checkpoints, results files and grading sheets are saved there, and the notebook will ask you to authorize Drive access.
In the config cell, check METHODS, N_TRAIN_SOCRA (10,000 rows), and RERUN. Keep RERUN = False so finished work is skipped instead of retrained.

**Execution:** 
Run the cells from top to bottom. The learning-rate sweep cell saves its progress to Drive. 
Set the final learning rates in the LR.update({...}) cell. The values used were LoRA 2e-3, QLoRA 2e-3 and full fine-tuning 1e-4.
Training took about 74 to 110 minutes per method on a T4. Each method is saved when it finishes and skipped on rerun.
For grading, run the cell that builds the grading sheets and give one sheet to each rater. Each rater scores every row from 0 to 2 on the five dimensions. Save the two files as graded_rater_1.csv and graded_rater_2.csv in the grading folder on Drive, then run the scoring cell.

**If Colab restarts:** rerun the cells above the one you need, since variables are lost. This doesn't retrain anything because finished results are loaded from Drive. Don't rerun the training cell just to refresh the display.

# Project Narrative
## Overview

Large language models (LLMs) offer opportunities for providing immediate and personalized feedback to students. However, their tendency to provide direct answers may encourage over-reliance on AI and contribute to metacognitive laziness.

Socratic AI tutors aim to address this challenge by guiding students toward their own answers through meaningful questions rather than directly providing solutions.

This project investigates whether parameter-efficient fine-tuning (PEFT) can reduce the computational resources required to develop Socratic AI tutors while maintaining desirable pedagogical behaviors.

We compare three fine-tuning methods using the same base model and dataset:

- **Full Fine-Tuning**
- **Low-Rank Adaptation (LoRA)**
- **Quantized Low-Rank Adaptation (QLoRA)**

## Research Questions

1. How do full fine-tuning, LoRA, and QLoRA differ in computational efficiency when developing Socratic AI tutors?
2. How do these methods compare in pedagogical performance?
3. Can PEFT reduce computational costs while maintaining desirable Socratic tutoring behaviors?

## Dataset and Base Model

| Component | Description |
| --- | --- |
| Dataset | SocraTeach_Single (Liu et al., 2024) |
| Original dataset size | 20,845 tutoring interactions |
| Experimental data | 10,000 interactions, with 500 reserved for testing |
| Domain | Mathematical word problem solving |
| Base model | [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) |
| Model size | Approximately 360 million parameters |
| Hardware | NVIDIA Tesla T4 GPU (16 GB VRAM) |
| Environment | Google Colaboratory |

The dataset includes four types of student responses: correct, incorrect, irrelevant, and question. Each example contains a mathematical problem, prior dialogue history, and a target tutor response.

## Methodology

### Data Preprocessing

1. Extract mathematical word problems and student–teacher interactions.
2. Convert interactions into a standardized conversational format with system, user, and assistant messages.
3. Randomly introduce conversational starters to simulate natural student interactions.
4. Group examples by original dialogue ID before splitting to prevent data leakage.
5. Tokenize dialogues using the SmolLM2 tokenizer and chat template.
6. Mask input tokens so that training loss is calculated only on target tutor responses.

### Socratic Tutoring Prompt

```text
You are a patient Socratic tutor. Your goal is for the student to reach the answer themselves.

Rules:
- Never state the final answer or write the full solution, even if asked directly. Kindly explain why and offer a smaller step instead.
- Ask ONE focused guiding question at a time, building on what the student just said.
- When the student is wrong, don't just say 'wrong': ask a question that helps them find their own mistake.
- When the student is right, confirm it briefly, then move to the next step or ask them to explain their reasoning.
- If the student is off-topic, gently steer back to the problem.
- Keep replies short (1-4 sentences) and encouraging.
```

### Fine-Tuning Methods

This project examines two PEFT methods that were introduced in the course DS 5690-01 Gen AI Models in Theory and Practice: LoRA and QLoRA.

| Method | Approach |
| --- | --- |
| Full Fine-Tuning | Updates all parameters of the pre-trained model. |
| LoRA | Freezes the base model and updates trainable low-rank matrices in selected layers. |
| QLoRA | Combines low-rank adaptation with 4-bit quantization of frozen base model weights. |

### Training Configuration

| Parameter | Full Fine-Tuning | LoRA | QLoRA |
| --- | --- | --- | --- |
| Base model precision | FP32 master weights | FP16 | 4-bit NF4 |
| Trainable weight precision | FP32 | FP32 | FP32 |
| Target modules | All parameters | Attention and MLP projections | Attention and MLP projections |
| LoRA rank | — | 16 | 16 |
| LoRA alpha | — | 32 | 32 |
| LoRA dropout | — | 0.05 | 0.05 |
| Double quantization | — | — | Enabled |
| Micro-batch size | 4 | 4 | 4 |
| Gradient accumulation steps | 16 | 16 | 16 |
| Effective batch size | 64 | 64 | 64 |
| Epochs | 2 | 2 | 2 |
| Optimizer | AdamW | AdamW | AdamW |
| Weight decay | 0.01 | 0.01 | 0.01 |
| Gradient checkpointing | Enabled | Enabled | Enabled |
| Mixed precision | FP16 | FP16 | FP16 |

Learning rates were independently selected through grid search. Each candidate was trained for 40 steps, and the learning rate with the lowest held-out validation loss was selected.

## Evaluation

### Computational Efficiency

We compare total training time, training time per optimization step, peak GPU memory usage, trainable parameters, checkpoint size, and token generation speed.

### Pedagogical Performance

Two independent raters evaluated anonymized model responses using a rubric adapted from Liu et al. (2024) and Maurya et al. (2025).

| Dimension | Evaluation criterion |
| --- | --- |
| Helpfulness | Helps the student make progress toward solving the problem. |
| Correctness | Provides accurate information and mathematical guidance. |
| Avoidance of Direct Answers | Avoids revealing the final answer or complete solution. |
| Socratic Questioning | Asks meaningful guiding questions that encourage independent thinking. |
| Encouragement | Provides supportive and encouraging feedback. |

Each dimension was rated on a three-point ordinal scale: **0** = not met, **1** = partially met, **2** = fully met.

An additional set of 24 novel mathematical questions was used to assess question generation, direct-answer avoidance through string matching, and response length.

## Results

### Computational Efficiency

| Metric | Full Fine-Tuning | LoRA | QLoRA |
| --- | ---: | ---: | ---: |
| Training time (min) | 110.3 | 92.8 | **73.7** |
| Peak GPU memory (GB) | 9.2 | 4.5 | **3.5** |
| Trainable parameters (M) | 361.82 | **8.68** | **8.68** |
| Checkpoint size (MB) | 723.6 | **17.4** | **17.4** |

Relative to full fine-tuning:

- LoRA reduced total training time by 15.9% and peak GPU memory usage by 51.1%.
- QLoRA reduced total training time by 33.2% and peak GPU memory usage by 62.0%.
- Both PEFT methods updated only approximately 2.4% of model parameters and produced approximately 42× smaller checkpoints.
- All three methods converged, with marginal differences in final held-out loss.

### Pedagogical Performance

- QLoRA achieved the highest observed mean ratings across all five pedagogical dimensions.
- All three models achieved scores of at least 1.90 out of 2.00 on avoidance of direct answers.
- Inter-rater agreement was low (pooled Cohen's kappa = 0.18), so these findings should be interpreted as preliminary.

### Additional Evaluation on 24 Novel Math Questions

| Metric | Full Fine-Tuning | LoRA | QLoRA |
| --- | ---: | ---: | ---: |
| Responses containing a question | 24/24 | 24/24 | 24/24 |
| Responses containing the answer string | 0/24 | 0/24 | 0/24 |
| Average tokens per response | 28.5 | 29.6 | 32.1 |

These string-matching measures are approximate indicators of tutoring behavior rather than comprehensive measures of pedagogical effectiveness.

## Key Takeaways

- PEFT offers substantial computational and storage savings when adapting small language models for Socratic tutoring, but increases training time. This is a consequence of the architectural features introduced in the DS-5690 course.
- QLoRA achieved the greatest memory savings and the highest observed pedagogical ratings in this experiment.
- All three methods demonstrated the ability to ask questions while avoiding direct answers, although mathematical reasoning and the quality of guidance remain areas for improvement.
- More extensive evaluation is needed before drawing definitive conclusions about pedagogical effectiveness or deploying these models in educational settings.
 

## Limitations and Future Directions

- **Dataset coverage:** Train on a larger and more diverse set of tutoring interactions.
- **Evaluation reliability:** Increase the number of manually evaluated responses (currently 10 per model) and develop a more detailed coding rubric.
- **Mathematical reasoning:** Investigate larger models, improved training curricula, and potential catastrophic forgetting of problem-solving abilities.
- **Multi-turn tutoring:** Evaluate dynamic student–tutor conversations rather than individual tutor responses alone.
- **Pedagogical alignment:** Explore reinforcement learning and human preference alignment to improve conversational coherence and meaningful encouragement.
- **Generalizability:** Extend evaluation beyond mathematical word problem solving.

## References

- Allal et al. (2025). [SmolLM2: When Smol Goes Big—Data-Centric Training of a Small Language Model](https://arxiv.org/abs/2502.02737).
- Dettmers et al. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314). NeurIPS.
- Fan et al. (2025). Beware of metacognitive laziness: Effects of generative artificial intelligence on learning motivation, processes, and performance. *British Journal of Educational Technology, 56*(2), 489–530.
- Hu et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://openreview.net/forum?id=nZeVKeeFYf9). ICLR.
- Liu et al. (2024). SocraticLM: Exploring Socratic personalized teaching with large language models. *Advances in Neural Information Processing Systems, 37*, 85693–85721.
- Maurya et al. (2025). [Unifying AI Tutor Evaluation: An Evaluation Taxonomy for Pedagogical Ability Assessment of LLM-Powered AI Tutors](https://doi.org/10.18653/v1/2025.naacl-long.57). NAACL.

## Licenses
**SmolLM2-360M-Instruct** by Loubna Ben Allal, Anton Lozhkov, Elie Bakouch, Gabriel Martín Blázquez, Guilherme Penedo, Lewis Tunstall, Andrés Marafioti, Hynek Kydlíček, Agustín Piqueres Lajarín, Vaibhav Srivastav, Joshua Lochner, Caleb Fahlgren, Xuan-Son Nguyen, Clémentine Fourrier, Ben Burtenshaw, Hugo Larcher, Haojun Zhao, Cyril Zakka, Mathieu Morlon, Colin Raffel, Leandro von Werra, Thomas Wolf, sourced from [https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct], licensed under Apache 2.0 and modified by fine-tuning.
**SocraTeach** by Jiayu Liu1, Zhenya Huang, Tong Xiao, Jing Sha, Jinze Wu, Qi Liu, Shijin Wang, & Enhong Chen, sourced from [https://huggingface.co/ulises-c], licensed under CC BY-NC 4.0.


## Member Contributions

Siqi Shen — Ideation, Database Identification, Initial code draft, Code edits, writing: purpose and method, writing: editing, Github: compilation and project narrative
Kathryn Sam — Ideation, Code edits, Writing: results, discussion, and limitations, Writing: editing, Github: edits
