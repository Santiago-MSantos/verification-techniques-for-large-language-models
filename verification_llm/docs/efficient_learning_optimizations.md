# Efficient Learning Optimizations

This document explains the benchmark components used in the notebook and how the optimized path differs from the baseline.

## Baseline Configuration

The baseline uses the old learner plus the old GPT wrapper and `CustomPAC`.

- `OldGeneralLStarLearner` is the legacy L* implementation.
- `OptimizedTeacherFilterGPT2GuidedAcceptorWrapperTopK` is the non-batch wrapper.
- `CustomPAC` performs equivalence queries one sequence at a time.

This path is useful as the control group because it keeps the learning loop simple, but it performs the most teacher calls during an equivalence query.

## GeneralTeacher

`GeneralTeacher` is the shared bridge between the learner and the model wrapper.

It tracks:
- membership queries
- equivalence queries
- teacher calls made inside equivalence queries

The extra teacher-call metric is important because two configurations can issue the same number of EQs while making very different numbers of actual target-model calls.

## CustomPAC

`CustomPAC` is the sequential PAC strategy.

Behavior:
- generates a sample of words for each EQ
- calls the target model one sequence at a time
- compares each result to the hypothesis one by one

This strategy is easy to reason about, but it is the least efficient option for batch-capable wrappers.

## BatchPAC

`BatchPAC` keeps the same PAC logic but batches the target-model side of the equivalence query.

What changes:
- the target wrapper receives one batch call per EQ instead of many single-sequence calls
- the learner still sees the same EQ count, but the teacher-call count drops sharply

That is the main metric the notebook now records in addition to the EQ count.

## BatchPAC V2

`BatchPAC_v2` adds memory-oriented optimizations on top of `BatchPAC`.

Key improvements:
- chunked processing of large sample sets
- explicit cleanup after each chunk
- adaptive chunk sizing for GPU-friendly batches
- more stable epsilon-star computation using log-gamma

This version is the better choice when sample sizes are large or memory is tight.

## GPTBatchAcceptorWrapper

The batch wrapper evaluates many sequences at once.

It:
- filters sequences through the guide
- tokenizes in batches
- checks GPT logits in a single GPU call for each mini-batch

Compared with the old wrapper, this reduces Python overhead and improves throughput when the learner requests many membership queries.

## GPTBatchAcceptorWrapper V2

`GPTBatchAcceptorWrapper_v2` keeps the batch behavior but focuses more on memory cleanup.

It:
- processes the guide in smaller blocks
- releases temporary tensors sooner
- is intended for large runs or constrained GPUs

This is the wrapper used in the best configuration.

## Learner Metrics

The notebook compares:
- learning time
- number of states in the learned DFA
- EQ count
- teacher-call count inside EQs
- membership-query count

Those metrics together show both algorithmic efficiency and the amount of actual work performed by the target model.

## Benchmark Model Manifest

The `models/benchmark_models.json` file lists placeholder benchmark entries.

It is meant to become the single place where you register model files for later comparisons between the baseline and the optimized configuration.

When real serialized models are available, update that manifest and keep the notebook unchanged.
