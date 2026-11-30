# **LLM Meeting Recap**

	In today’s LLM meeting, we discussed the failures of S2 v2 training and potential fixes, the S2 v3 corpus and its training results, developing the best possible [AGENTS.md](http://AGENTS.md) files, compute usage and timelines, and other tests.

# **S2 v2 Training Failures**

	In addition to the failures and fixes listed in the previous memo, Dan identified more failure modes and potential fixes. In short, the additional failure modes were:

**Reasoning Leakage:** Leakage from reasoning traces was induced when building the more token-intensive S2 v2. The corpus examples leaked information through the following mechanisms:

* The first thinking block was the field list of the final answer,

* In traces with a backend failure, the first block already lists failed\_tool, error\_code, and partial\_results, despite the error not appearing until the tool call block.

Because reasoning steps are not derived from the input or context, the model memorizes reasoning patterns instead of deriving them based on input, which is the opposite of what we intended.

**Reasoning Length \- Derivations vs. Copying Questions:** Additionally, the token length of all reworked traces expanded greatly. However, not all questions require such detailed worked reasoning, especially those that involve mere copying or simple answers. Therefore, the reasoning is unnecessary, errors can compound across additional tokens, and the model learns adversarial patterns during training. However, worked reasoning did improve performance for questions that truly require it, such as derivation questions. 

**Oversampling Contrastive Pairs:** In v1 of the corpus, contrastive pairs did not occur frequently enough, MENTOR-RL was biased to the primary trace. However, in v2, too many contrastive pairs were included, leading to modeling collapse. Future stages must find the proper balance between high-frequency and low-frequency question variations.

**Identifier Leakage:** While multiplexes and layers were controlled for leakage, identifiers were not. Balancing the sampled genes in multiplexes according to their actual frequency in the data is crucial to creating a training distribution that generalizes to real-world scenarios.

**S2 Training Fixes**

	In addition to the next steps in my previous memo, Dan recommended a few more changes. Primarily, the first thinking block of a turn can only contain what the request and context imply; failure fields should only appear after a failure is in context. More generally, reasoning should only follow items that appear in the previous context, such as harness information, a user query, or the tool call in the second reasoning block. This circumvent the reasoning leakage that according in S2 v2.

	Additionally, the corpus should be rebalanced properly: upsampled rare branches should never exceed the ordinary branching sharing its request form.

	Finally, reasoning detail should be considered on a question-type basis. Instead of adding more reasoning to all question types, simple questions that only require copying or direct answering should have shorter reasoning traces, while questions that require derivation should include more detailed, step-by-step reasoning. That is, reasoning length should correlate with question difficulty.

# **S2 v3 Additions**

	We also discussed v3 of the S2 corpus, which was trained and evaluated overnight. The v3 corpus achieved the highest accuracy score so far by 1%, moving from 80% → 81.3% structured accuracy. The updated dashboard is attached with this memo. 

	Several changes were made to this corpus from v3. Since v2 regressed compared to v1, we used the v1 corpus as our base for edits. V3 had rewrites of reasoning for every row, with no protected types, unlike v2. Training hyperparameters were the same as v1 and v2, except for the number of updates (1,371 in v1/v3 vs. 1,679 in v2). The following table provides a breakdown of each corpus.

|  | v1 | v2-nl | v3 |
| :---: | :---: | :---: | :---: |
| Training rows (total) | 252,160 | 308,920 | 252,160 |
| S2 rows | 201,728 | 247,136 | 201,728 |
| Rows per type | 512 for all 394 | 512 for 280 types; 114 expanded (79 to 1,024, 35 to 528–1,008) | 512 for all 394 |
| Contrastive pairs | none | 640 | none (removed) |
| S0/S1 replay rows | 12,608 / 37,824 | 15,446 / 46,338 (grown to keep the 80/15/5 mix) | 12,608 / 37,824 (identical to v1) |
| Types whose reasoning changed | — | 208 revised; 186 protected left byte-identical to v1 | all 394 |
| Reasoning style | short, generic restatement of the rules | revised types: long English "Request. / Identities. / Evidence. / Decision." template | short and specific to the row: names the evidence IDs, values and the exact call |
| Reasoning chars per row, median (protected / revised) | 857 / 992 | 857 / 4,568 | 496 / 593 |
| Reasoning chars per turn, median (protected / revised) | 439 / 475 | 439 / 2,530 | 234 / 283 |
| Longest reasoning in a row (chars) | 3,729 | 16,993 | 3,648 |
| Distinct reasoning templates per type, median (IDs and numbers masked; protected / revised) | 2 / 2 | 2 / 94.5 | 2 / 2 |
| Longest training row (tokens) | 7,368 | 8,131 | 7,355 |
| Other changes besides reasoning | — | the added rows | none, except 64 S2.7.13 rows: injected empty pages removed (6 → 4 calls) |

	The next table shows the accuracies across corpus versions. V3 still suffered from a regression on the “unchanged” types (although they were edited in V3), while failing types improved overall.

| Group | Rows | v1 | v2-nl | v3 | v3 − v2-nl | v3 − v1 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| All 394 types | 25,216 | 80.58 ± 0.25 | 70.26 ± 0.29 | 81.38 ± 0.25 | \+11.13 ± 0.33 | \+0.80 ± 0.30 |
| 186 protected | 11,904 | 98.89 ± 0.10 | 84.00 ± 0.34 | 90.68 ± 0.27 | \+6.69 ± 0.40 | −8.21 ± 0.28 |
| 208 revised | 13,312 | 64.21 ± 0.42 | 57.97 ± 0.43 | 73.07 ± 0.38 | \+15.10 ± 0.51 | \+8.86 ± 0.49 |

Additionally, I implemented an accuracy tracker during generation. Every 200 optimizer updates, generation is called on a small subset of validation questions. This allows us to track metrics such as structured accuracy, accuracy by fields, and formatting as the model trains, giving us a better picture of expected results. Structured accuracy during validation correlated with structured accuracy on the test set, which is a good sign, as it allows us to forecast test performance from validation metrics. 

# [**AGENTS.md**](http://AGENTS.md) **Tips**

	I also added an [AGENTS.md](http://AGENTS.md) file to the MENTOR-RL repo, using guidance from several blog posts and a paper from ETH-Zurich. Bryan gave good feedback on balancing human-written vs. LLM-written agents files. I think that asking coding agents for their feedback on the file will be helpful for improving it in the future, and this will be a “living document” in that it will be continuously updated as we work. 

# **Compute Usage and Other Tests**

	We’re still well under our compute allocation for the year. The allocation lasts until the end of January, but we’ve only used 1/7 of the node hours that we have. Therefore, we can and should use more compute. One way to do this is to test a broader suite of models. I will run the following tests over the weekend:

* **Gpt-oss-120b full fine-tuning across the S0, S1, and S2 corpora:** right now, LoRA appears to provide enough capacity for learning, but full fine-tuning may provide marginal gains on more detailed tasks. However, there’s a higher risk of catastrophic forgetting, so it’s important to evaluate model performance across all stages.

* **Inkling with LoRA:** Inkling is a much larger model that oss-120b. Theoretically, this added capacity should enable more learning and generalization capability; however, we need to see this empirically before making any conclusions. Inkling with LoRA may provide a balance between training speed and added capacity.

* **Inkling full fine-tuning:** This will provide us with the most capacity, but also runs the highest risk of overfitting. Once again, it’s important to compare this suite of models against each other. 

Some combination of LoRA and full-fine tuning may be the most appropriate as well. These results will give us more performance data to work from

# **Other Questions and Next Steps**

	I will incorporate the additional feedback from Dan, using the v3 corpus as a base to improve on. I have reduced the number of items tracked by the val generation tracker to 10, and tracked it in the same WandB run as training. I will also implement the runs with other models to analyze performance across model types. 

	Additionally, we discussed the possibility of breaking up S2 into smaller subsections. While this may make editing, training, and scrutinizing the corpus easier, it may also hurt generalization. Therefore, we should give this some more thought. Dan will provide more input to this question later today.