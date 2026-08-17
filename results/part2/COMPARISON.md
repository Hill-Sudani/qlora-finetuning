# Part 2 results: full fine-tuning vs LoRA vs QLoRA

Hardware: **NVIDIA GeForce RTX 3050 Laptop GPU**, 4095.5 MB total VRAM (~3305.7 MB free with the Windows desktop running). PyTorch 2.13.0+cu126, CUDA 12.6.


## gpt2

| Run | Status | Trainable params | % of model | Peak alloc | Peak reserved | Fits in VRAM? | Time | s/step | Val loss | Val PPL |
|---|---|---|---|---|---|---|---|---|---|---|
| `gpt2_base` | ok | 124,439,808 | 100.000% | 821 MB | 1650 MB | yes | -- min | -- | 3.2734 | 26.40 |
| `gpt2_full` | ok | 124,439,808 | 100.000% | 3699 MB | 5766 MB | **NO - spilled to host RAM** | 3.6 min | 0.681 | 2.7427 | 15.53 |
| `gpt2_full_realcap` | **OOM** | 124,439,808 | 100.000% | 3060 MB | 3250 MB | **NO - OOM** | -- | -- | -- | -- |
| `gpt2_lora` | ok | 294,912 | 0.236% | 1699 MB | 4036 MB | marginal (at the ceiling) | 1.9 min | 0.322 | 2.7934 | 16.34 |
| `gpt2_lora_r1` | ok | 36,864 | 0.030% | 1694 MB | 4030 MB | marginal (at the ceiling) | 29.7 min | 5.384 | 2.8487 | 17.27 |
| `gpt2_lora_r16` | ok | 589,824 | 0.472% | 1704 MB | 4042 MB | marginal (at the ceiling) | 3.4 min | 0.627 | 2.7781 | 16.09 |
| `gpt2_lora_r32` | ok | 1,179,648 | 0.939% | 1715 MB | 4052 MB | marginal (at the ceiling) | 5.6 min | 1.000 | 2.7672 | 15.91 |
| `gpt2_lora_r4` | ok | 147,456 | 0.118% | 1696 MB | 4034 MB | marginal (at the ceiling) | 8.0 min | 1.520 | 2.8102 | 16.61 |
| `gpt2_qlora` | ok | 294,912 | 0.236% | 1838 MB | 4126 MB | **NO - spilled to host RAM** | 2.5 min | 0.422 | 2.8230 | 16.83 |

> Physical VRAM is 4096 MB, of which only ~3300 MB is free with a desktop session running. **Peak reserved** is the figure that has to fit; a run whose reserved peak exceeds physical VRAM did not fit - Windows' CUDA system-memory fallback silently paged it through host RAM instead of raising OOM. 'Marginal' means within 90-100% of physical, which is within the noise of the evaluation memory spike.


**Adapter sizes on disk**

| Run | Adapter size |
|---|---|
| `gpt2_lora` | 1161 KB |
| `gpt2_lora_r1` | 153 KB |
| `gpt2_lora_r16` | 2313 KB |
| `gpt2_lora_r32` | 4617 KB |
| `gpt2_lora_r4` | 585 KB |
| `gpt2_qlora` | 1161 KB |

**Induction-head strength before and after fine-tuning**

`before` is measured after the model is built but before any training step, so for `qlora` it isolates the effect of 4-bit quantisation alone. ICL score is (loss on 1st copy - loss on 2nd copy) of a repeated random sequence; higher means more in-context copying.

| Run | Max head (before) | Max head (after) | Top-5 mean (before) | Top-5 mean (after) | ICL (before) | ICL (after) |
|---|---|---|---|---|---|---|
| `gpt2_base` | 0.9308 (L5H1) | 0.9308 (L5H1) | 0.9092 | 0.9092 | +11.312 | +11.312 |
| `gpt2_full` | 0.9308 (L5H1) | 0.9645 (L5H1) | 0.9092 | 0.9285 | +11.312 | +11.382 |
| `gpt2_lora` | 0.9316 (L5H1) | 0.9525 (L5H1) | 0.9102 | 0.9212 | +11.302 | +11.322 |
| `gpt2_qlora` | 0.9084 (L5H1) | 0.9354 (L5H1) | 0.8848 | 0.9090 | +11.285 | +11.351 |

## gpt2-medium

| Run | Status | Trainable params | % of model | Peak alloc | Peak reserved | Fits in VRAM? | Time | s/step | Val loss | Val PPL |
|---|---|---|---|---|---|---|---|---|---|---|
| `gpt2-medium_base` | ok | 354,823,168 | 100.000% | 1753 MB | 2564 MB | yes | -- min | -- | 2.8862 | 17.92 |
| `gpt2-medium_full` | **OOM** | 354,823,168 | 100.000% | 2738 MB | 2978 MB | **NO - OOM** | -- | -- | -- | -- |
| `gpt2-medium_full_realcap` | **OOM** | 354,823,168 | 100.000% | 3143 MB | 3216 MB | **NO - OOM** | -- | -- | -- | -- |
| `gpt2-medium_lora` | ok | 786,432 | 0.221% | 1379 MB | 1908 MB | yes | 6.1 min | 2.216 | 2.5451 | 12.74 |
| `gpt2-medium_qlora` | ok | 786,432 | 0.221% | 1220 MB | 1348 MB | yes | 10.2 min | 3.706 | 2.5671 | 13.03 |

> Physical VRAM is 4096 MB, of which only ~3300 MB is free with a desktop session running. **Peak reserved** is the figure that has to fit; a run whose reserved peak exceeds physical VRAM did not fit - Windows' CUDA system-memory fallback silently paged it through host RAM instead of raising OOM. 'Marginal' means within 90-100% of physical, which is within the noise of the evaluation memory spike.


**Adapter sizes on disk**

| Run | Adapter size |
|---|---|
| `gpt2-medium_lora` | 3084 KB |
| `gpt2-medium_qlora` | 3084 KB |

**Induction-head strength before and after fine-tuning**

`before` is measured after the model is built but before any training step, so for `qlora` it isolates the effect of 4-bit quantisation alone. ICL score is (loss on 1st copy - loss on 2nd copy) of a repeated random sequence; higher means more in-context copying.

| Run | Max head (before) | Max head (after) | Top-5 mean (before) | Top-5 mean (after) | ICL (before) | ICL (after) |
|---|---|---|---|---|---|---|
| `gpt2-medium_base` | 0.9713 (L9H9) | 0.9713 (L9H9) | 0.9237 | 0.9237 | +11.196 | +11.196 |
| `gpt2-medium_lora` | 0.9751 (L9H9) | 0.9765 (L9H9) | 0.9272 | 0.9319 | +11.694 | +11.756 |
| `gpt2-medium_qlora` | 0.9521 (L9H9) | 0.9610 (L9H9) | 0.9170 | 0.9163 | +11.500 | +11.411 |


# Sample generations

Greedy decoding (`do_sample=False`), identical prompts and identical decoding settings for every run, so differences come from the weights alone.


### Prompt: Why is the sky blue?

**`gpt2_base`**

```
The sky blue is a color that is used to represent the color of the sky. It is a color that is used to represent the color of the sky. It is a color that is used to represent the color of the sky. It is a color that is used to represent the color of the sky. It is a color that is used to represent the color of the sky. It is a color that is used to represent the color of the sky. It is a color that is used
```

**`gpt2_full`**

```
The sky blue is a color that is associated with the sun. It is a color that is associated with the sun.
```

**`gpt2_lora`**

```
The sky blue is a color that is associated with the sky. It is a color that is associated with the sky. It is a color that is associated with the sky.
```

**`gpt2_lora_r1`**

```
The sky blue is a color that is used to represent the sky. It is a color that is used to represent the sky. It is a color that is used to represent the sky. It is a color that is used to represent the sky.
```

**`gpt2_lora_r16`**

```
The sky blue is a color that is used to represent the sky. It is a color that is used to represent the sky. It is a color that is used to represent the sky.
```

**`gpt2_lora_r32`**

```
The sky blue is a color that is associated with the sun, moon, and stars. It is a color that is associated with the sun, moon, and stars.
```

**`gpt2_lora_r4`**

```
The sky blue is a color that is used to represent the sky. It is a color that is used to represent the sky. It is a color that is used to represent the sky.
```

**`gpt2_qlora`**

```
The sky blue is a color that is associated with the sky. It is a color that is associated with the sky. It is associated with the sun, moon, and stars.
```

**`gpt2-medium_base`**

```
The sky blue color is a result of the sun's rays hitting the Earth's surface. The sun's rays are reflected off the Earth's surface and are reflected back into space. The sun's rays are also reflected off the Earth's surface and are reflected back into space. The sun's rays are also reflected off the Earth's surface and are reflected back into space. The sun's rays are also reflected off the Earth's surface and are reflected back into space. The sun's rays are also
```

**`gpt2-medium_lora`**

```
The sky blue is a color that is associated with the sun, the moon, and the stars.
```

**`gpt2-medium_qlora`**

```
The sky blue sky is due to the sun's energy being absorbed by the atmosphere.
```


### Prompt: Give me three tips for staying focused while studying.

**`gpt2_base`**

```
I'm not sure how to respond to this question. I'm not sure how to respond to this question.

### Conclusion:

I'm not sure how to respond to this question. I'm not sure how to respond to this question.

### References:

[1] http://www.ncbi.nlm.nih.gov/pubmed/17012589

[2] http://www.ncbi.nlm.nih.
```

**`gpt2_full`**

```
1. Don't be afraid to ask questions. Ask questions that are not easy to answer. Ask questions that are not easy to answer. Ask questions that are not easy to answer. Ask questions that are not easy to answer. Ask questions that are not easy to answer. Ask questions that are not easy to answer. Ask questions that are not easy to answer. Ask questions that are not easy to answer. Ask questions that are not easy to answer. Ask questions that are not easy to answer.
```

**`gpt2_lora`**

```
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task at hand.
Focus on the task
```

**`gpt2_lora_r1`**

```
Focus on the things that matter.
### Focus on the things that matter.
### Focus on the things that matter.
### Focus on the things that matter.
### Focus on the things that matter.
### Focus on the things that matter.
### Focus on the things that matter.
### Focus on the things that matter.
### Focus on the things that matter.
### Focus on the things that matter.
### Focus on the things that matter.
### Focus
```

**`gpt2_lora_r16`**

```
1. Focus on the things you are studying.
2. Focus on the things you are studying.
3. Focus on the things you are studying.
4. Focus on the things you are studying.
5. Focus on the things you are studying.
6. Focus on the things you are studying.
7. Focus on the things you are studying.
8. Focus on the things you are studying.
9. Focus on the things you are studying.
10
```

**`gpt2_lora_r32`**

```
1. Focus on the things you are studying.
2. Focus on the things you are studying.
3. Focus on the things you are studying.
4. Focus on the things you are studying.
5. Focus on the things you are studying.
6. Focus on the things you are studying.
7. Focus on the things you are studying.
8. Focus on the things you are studying.
9. Focus on the things you are studying.
10
```

**`gpt2_lora_r4`**

```
Focus on the things you are studying.
Focus on the things you are studying.
Focus on the things you are studying.
Focus on the things you are studying.
Focus on the things you are studying.
Focus on the things you are studying.
Focus on the things you are studying.
Focus on the things you are studying.
Focus on the things you are studying.
Focus on the things you are studying.
Focus on the things you are studying.
Focus
```

**`gpt2_qlora`**

```
Focus on the things you want to do.
Focus on the things you want to do.
Focus on the things you want to do.
Focus on the things you want to do.
Focus on the things you want to do.
Focus on the things you want to do.
Focus on the things you want to do.
Focus on the things you want to do.
Focus on the things you want to do.
Focus on the things you want to do.
```

**`gpt2-medium_base`**

```
I'm not sure what you mean by "stay focused." I'm not sure if you mean that you should be studying for a test or if you mean that you should be studying for a class. I'm not sure if you mean that you should be studying for a test or if you mean that you should be studying for a class. I'm not sure if you mean that you should be studying for a test or if you mean that you should be studying for a class. I'm not
```

**`gpt2-medium_lora`**

```
Focus on the task at hand.
Focus on the task at hand. Focus on the task at hand. Focus on the task at hand. Focus on the task at hand. Focus on the task at hand. Focus on the task at hand.
```

**`gpt2-medium_qlora`**

```
1. Don't get distracted by distractions.
2. Don't get distracted by distractions.
3. Don't get distracted by distractions.
```


### Prompt: What is the difference between a list and a tuple in Python?

**`gpt2_base`**

```
The difference between a list and a tuple is that the list is a tuple, whereas the tuple is a list.

### What is the difference between a list and a tuple in Python?

### Response:

The difference between a list and a tuple is that the list is a tuple, whereas the tuple is a list.

### What is the difference between a list and a tuple in Python?

### Response:

The difference between a list and a
```

**`gpt2_full`**

```
A list is a list of elements. A tuple is a tuple of elements.
```

**`gpt2_lora`**

```
A list is a list of elements. A tuple is a tuple of elements.
A list is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements
```

**`gpt2_lora_r1`**

```
A list is a list of elements. A tuple is a tuple of elements.
A list is a list of elements. A tuple is a tuple of elements.
A tuple is a tuple of elements. A tuple is a tuple of elements.
A tuple is a tuple of elements. A tuple is a tuple of elements.
A tuple is a tuple of elements. A tuple is a tuple of elements.
A tuple is a tuple of elements. A tuple is a tuple of elements
```

**`gpt2_lora_r16`**

```
A list is a list of elements. A tuple is a tuple of elements.
A list is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements
```

**`gpt2_lora_r32`**

```
A list is a list of elements. A tuple is a tuple of elements.
```

**`gpt2_lora_r4`**

```
A list is a list of elements. A tuple is a tuple of elements.
A list is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements.
A tuple is a list of elements. A tuple is a list of elements
```

**`gpt2_qlora`**

```
A list is a list of elements. A tuple is a tuple of elements. A list is a list of elements. A tuple is a list of elements. A tuple is a list of elements. A tuple is a list of elements. A tuple is a list of elements. A tuple is a list of elements. A tuple is a list of elements. A tuple is a list of elements. A tuple is a list of elements. A tuple is a list of elements. A tuple is a
```

**`gpt2-medium_base`**

```
A list is a collection of items. A tuple is a collection of items.

### Instruction:

What is the difference between a list and a tuple in Python?

### Response:

A list is a collection of items. A tuple is a collection of items.

### Instruction:

What is the difference between a list and a tuple in Python?

### Response:

A list is a collection of items. A tuple is a collection
```

**`gpt2-medium_lora`**

```
A tuple is a list of items. A list is a list of items.
```

**`gpt2-medium_qlora`**

```
A tuple is a list of items. A list is a list of items.
```


### Prompt: Write a short poem about the ocean.

**`gpt2_base`**

```
Write a short poem about the ocean.

### Response:

Write a short poem about the ocean.

### Response:

Write a short poem about the ocean.

### Response:

Write a short poem about the ocean.

### Response:

Write a short poem about the ocean.

### Response:

Write a short poem about the ocean.

### Response:

Write a short poem about the ocean.
```

**`gpt2_full`**

```
The ocean is a beautiful place. It is a beautiful place to live. It is a beautiful place to work. It is a beautiful place to eat. It is a beautiful place to sleep. It is a beautiful place to eat. It is a beautiful place to sleep. It is a beautiful place to eat. It is a beautiful place to sleep. It is a beautiful place to sleep.
```

**`gpt2_lora`**

```
The ocean is a beautiful place. It is a beautiful place to live. It is a beautiful place to work. It is a beautiful place to eat. It is a beautiful place to sleep. It is a beautiful place to eat. It is a beautiful place to sleep. It is a beautiful place to eat. It is a beautiful place to sleep. It is a beautiful place to sleep. It is a beautiful place to sleep.
```

**`gpt2_lora_r1`**

```
The ocean is a beautiful place.
The ocean is a beautiful place.
```

**`gpt2_lora_r16`**

```
The ocean is a beautiful place. It is a place where you can see the sun, the moon, the stars, the ocean, and the stars. It is a place where you can see the sun, the moon, the stars, the ocean, and the stars.
```

**`gpt2_lora_r32`**

```
The ocean is a beautiful place. It is a place where you can see the beauty of the ocean. It is a place where you can see the beauty of the sea.
```

**`gpt2_lora_r4`**

```
The ocean is a beautiful place.
The ocean is a beautiful place.
```

**`gpt2_qlora`**

```
The ocean is a beautiful place.
```

**`gpt2-medium_base`**

```
Write a short poem about the ocean.

### Instruction:

Write a short poem about the ocean.

### Response:

Write a short poem about the ocean.

### Instruction:

Write a short poem about the ocean.

### Response:

Write a short poem about the ocean.

### Instruction:

Write a short poem about the ocean.

### Response:

Write a short poem about the ocean.
```

**`gpt2-medium_lora`**

```
The ocean is a beautiful place, and the ocean is beautiful people.
```

**`gpt2-medium_qlora`**

```
The ocean is a beautiful place.
```


### Prompt: Explain what a neural network is to a ten year old.

**`gpt2_base`**

```
This is a very good question. I think it's a good question. I think it's a good question. I think it's a good question. I think it's a good question. I think it's a good question. I think it's a good question. I think it's a good question. I think it's a good question. I think it's a good question. I think it's a good question. I think it's a good question. I think it's
```

**`gpt2_full`**

```
A neural network is a set of instructions that can be executed on a computer. It is a set of instructions that can be executed on a computer. It is a set of instructions that can be executed on a computer. It is a set of instructions that can be executed on a computer.
```

**`gpt2_lora`**

```
A neural network is a set of instructions that can be used to perform a task.
A neural network is a set of instructions that can be used to perform a task. A neural network is a set of instructions that can be used to perform a task. A neural network is a set of instructions that can be used to perform a task.
```

**`gpt2_lora_r1`**

```
A neural network is a set of instructions that are executed on a computer.
A neural network is a set of instructions that are executed on a computer. A neural network is a set of instructions that are executed on a computer. A neural network is a set of instructions that are executed on a computer. A neural network is a set of instructions that are executed on a computer. A neural network is a set of instructions that are executed on a computer. A neural network is a set of instructions that
```

**`gpt2_lora_r16`**

```
A neural network is a set of instructions that are used to process information. The instructions are stored in memory, and the information is stored in a set of instructions. The instructions are then used to perform various tasks, such as learning new skills, learning new skills, and learning new skills.
```

**`gpt2_lora_r32`**

```
A neural network is a set of instructions that are executed on a computer. The instructions are stored in memory and can be used to perform tasks. The instructions are stored in a database, and can be used to perform other tasks. The instructions are stored in a database, and can be used to perform other tasks.
```

**`gpt2_lora_r4`**

```
A neural network is a set of instructions that are stored in memory.
A neural network is a set of instructions that are stored in memory.
A neural network is a set of instructions that are stored in memory.
A neural network is a set of instructions that are stored in memory.
A neural network is a set of instructions that are stored in memory.
A neural network is a set of instructions that are stored in memory.
A neural network is a set of instructions that are
```

**`gpt2_qlora`**

```
A neural network is a set of instructions that are used to process information. A neural network is a set of instructions that are used to process information. A neural network is a set of instructions that are used to process information. A neural network is a set of instructions that are used to process information.
```

**`gpt2-medium_base`**

```
I'm not sure what you mean by "a neural network is a computer program that learns to solve a problem by using a set of inputs and outputs."

I'm not sure what you mean by "a neural network is a computer program that learns to solve a problem by using a set of inputs and outputs." I'm not sure what you mean by "a neural network is a computer program that learns to solve a problem by using a set of inputs and outputs." I'm not sure
```

**`gpt2-medium_lora`**

```
A neural network is a computer program that learns from data.
```

**`gpt2-medium_qlora`**

```
A neural network is a computer program that learns to solve problems using a set of inputs.
```
