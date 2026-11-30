# **S2 v2 Training Results**

	Unfortunately, the S2 v2 corpus decreased in overall structured accuracy, falling from around 80.58% structured accuracy to around 70.26%, dropping 10.33 ± 0.38 points. Both runs used the same test panel, answer key, and generation settings, so the drop cannot be attributed to scoring changes. The attached corpus viewer shows the v2-nl reasoning traces with standard errors.

	Most of the accuracy drop comes from 186 question types with unchanged training rows. Since these rows scored highly on v1, I left them unchanged in hopes that they would retain this performance, but this was not the case. I revised the remaining 208 question types, and their scores also dropped, but to a lesser extent.

| Question Types | Test Rows | v1 | v2-nl | Change |
| :---: | :---: | :---: | :---: | :---: |
| 186 unchanged (identical to v1) | 11,904 | 98.89% | 84.00% | \-14.89 |
| 206 revised (reasoning rewritten) | 13,312 | 64.21% | 57.97% | \-6.24 |
| All 394 | 25,216 | 80.58% | 70.26% | \-10.33 |

* **Collapses:** 66 protected types fell by more than 2 standard errors, and none rose. S2.8.8 went from 64/64 correct to 0, and S2.7.27 from 64 to 1\.

* **How they fail:** rows mostly fail by answering without a tool call they need. 490 unchanged rows expected one call and made none.

The leading explanation is that the longer changed reasoning template bled into unchanged question types. V1 remains the leading S2 version until a run beats it. The largest decreases were in families where most rows were rewritten. S2.9 and S2.11 rose because their rewritten types improved.

# **S2 v2-nl Changelog**

	V2-nl differs from v1 with rewritten reasoning, contrastive pairs, and more rows.

| Version | Changes | Training Run | Test Accuracy |
| :---: | :---: | :---: | :---: |
| v2-nl | V2 with revised types’ reasoning rendered deterministically to english. All else is identical to v2 | slurm-5944721: 1,679 updates on 184 nodes, repaired trainer | 70.26% |
| v2 | Reasoning rewritten for 208 types below 95% in v1, plus 640 contrastive pairs and 114 expanded types | N/A | N/A |
| v1 | First production corpus: 394 question types, 512 training rows each. | slurm-5856263: 1,371 updates on 184 nodes | 80.58% |

## **V2 corpus**

* Rewrote the reasoning of 208 types that scored below 95% in v1 to v2 trace conventions, specified in the previous memo. Answers, tool calls, and tool results did not change

* Kept 186 previously passing rows unchanged

* Added 640 contrastive pairs, 32 for each of 20 families and dimension cells

* Expanded 114 changed types

  * 79 types to 1,024 rows

  * 35 types to 528–1,008 rows

  * The other 94 types stayed at 512 rows each

* Deferred local 120b rewrites and more wording variation to a later version

## **V2-nl corpus**

* Rendered the reasoning of changed v2 types to English deterministically (151,904 rows and 279,857 thinking turns). An independent parser checked each value against the row’s facts

* In the gold traces, rewritten reasoning is about 4.7x longer: median 1,034 characters in v1 against 4,935 in v2-nl. The longest is 16,874 characters compared to 2,276 for protected types

* The longest training trace is 8,131 tokens of the 8,192 token limit.

## **Unchanged**

* Learning rate, cosine schedule, warmup, batch size, LoRA params

* Gradient clipping, seed

* S1 parent

# **Potential Failure Modes**

	There are several possible explanations for the worse performance on longer, more detailed reasoning traces. Some of these actually contradict our previous intuition, so they’re important to note and consider

1. **The model’s own reasoning drifts toward the long template:** Fine-tuning trains the model on reference reasoning, but at generation, the model must continue from its own reasoning, so small errors can compound ​​([Bengio et al., 2015](https://arxiv.org/abs/1506.03099)). Early mistakes in a chain can grow into large errors later ([Dziri et al., NeurIPS 2023](https://arxiv.org/abs/2305.18654)). Fine-tuning also transfers the overall structure of reasoning more than its content. Prior work has shown that shuffling the steps of a reasoning trace cost 13.3 accuracy points on some benchmarks, compared to wrong final answers, which cost 3.2 points of accuracy ([Li et al., 2025](https://arxiv.org/abs/2502.07374)). The model may be biased towards long reasoning traces, so previously passing question types that only had short reasoning traces can now fail. This is shown in the regression of untouched rows on the S2 v2-nl corpus.

2. **The extra length does no computation:** Chain-of-thought yields large gains mainly on math and logic, and much less elsewhere ([Sprague et al., ICLR 2025](https://arxiv.org/abs/2409.12183)). Theoretically, the strength of CoT is letting the model do step-by-step computations that it can’t do in a single pass ([Li, Liu, Zhou & Ma, ICLR 2024](https://arxiv.org/abs/2402.12875)). Most S2 types are still lookups and copies, so CoT may not help reasoning in this case. The v2 template mostly restates the request, the identities, and the evidence, following a templated formula (“Request… Identities… Evidence… Decision. Make the required call.”). Therefore, the reasoning is adding length without computation in most cases. Redundant reasoning also adds little accuracy and is most common on simple problems ([Chen et al., 2024](https://arxiv.org/abs/2412.21187)). This doesn’t contradict the lesson of previous memos that detail matters. However, expanded reasoning must be completely linked to the query, tool call, and answer, rather than just including boilerplate phrasing.

3. **Length costs tokens directly:** Longer inputs alone can lower accuracy, even when the model retries everything it needs ([Du et al., EMNLP Findings 2025](https://arxiv.org/abs/2510.05381)). In the latest test scenario, 113 rows ran past the 1,024-token limit for a tool-call turn and about 200 wrote broken final JSON. That’s roughly a point of the 10\.

4. **Two reasoning conventions inside one family:** In families with both unchanged and revised types, the corpus should teach a short convention and a long one for related questions. We know from previous memos that the model learns any cue the data allows, and here the reasoning style is a cue. Unchanged types fell most where most of their family was rewritten:

   1. S2.4: 77% of rows rewritten; unchanged types fell from 96% to 32%. 

   2. S2.7: 83% rewritten; 99% → 52%

   3. S2.6: 19% rewritten; 99% → 97%

To provide a counterpoint, long reasoning does help when the tokens are doing real computation ([Li et al., ACL Findings 2025](https://arxiv.org/abs/2502.12143)), ([Gandhi et al., 2024](https://arxiv.org/abs/2404.03683)). We just need to match the reason text with the actual computation being done.

# **Next Steps**

1. **Read what the model wrote on failed rows:** On unchanged types, classify each generated reasoning as v1 style or english template and record its length for failed and passed rows separately. If failures are stratified in the template style, this is evidence that failure modes 1 and 4 are confirmed.

2. **Add a generation-based early alarm:** Incorporate generation periodically during training, so we can see how structured accuracy changes with training time.

3. **Fix length failures in the builder:** Cap each tool-call turn’s reasoning at 1,024 tokens and check that every final answer is valid JSON. Keep evaluation limits fixed so that runs are comparable.

4. **Test reasoning style before rewriting the corpus:** If failure modes 1 and 4 hold, rebuild the three families where unchanged rows collapsed (S2.4, S2.7, S2.8) in two ways: short, row-specific reasoning for every type in the family, and the long template for every type. Run both tests on gpt-oss-20b first, and then confirm on 120b.

5. **Set the reasoning rules for v3 and S3:** Reasoning length should be determined by computation needed for each question type. Each family should use a single a single convention. Every sentence should be about the row in front of the model. This will apply to future stages like S3 as well. 