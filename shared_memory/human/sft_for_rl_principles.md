# Mid-training and SFT as preparation for RL: principles and reading list

Written 2026-11-19 after the S2 v2-nl gate failure. AGENTS.md principles 16–21 summarize this file.

**Scope and caveat.** The sources are papers and lab blog posts from 2024–2026. Most of their evidence comes from math, code and function calling, mostly on models from 3B to 70B. MENTOR-RL is a 120B MoE trained on structured graph tool use, so treat each principle as a hypothesis to test here, not as a settled result.

## Why this matters for MENTOR-RL

Stage 1 (S0–S9) is MENTOR-RL's mid-training. Its gates measure structured accuracy, but it has a second job: to produce a checkpoint that Stage 2 (branch trajectories, DPO, GRPO) can improve. The work below says these are different properties. A checkpoint can pass accuracy gates and still be a poor start for RL: its output format may be unstable, its samples may lack diversity, or its general language skills may have eroded. SFT choices that look neutral for accuracy also change what RL can do later. These include reasoning length, reasoning style, and how far the training text sits from what the model would write.

## Principles

### L1. Stage 1 decides what RL can find (AGENTS.md 16)

**Evidence**

- Yue et al. evaluated with pass@k at large k. RL-trained models win at k = 1, but their base models win at large k. RL mostly makes the model sample paths it could already produce, and it can narrow the set of problems the model solves at all.
- Zhang, Neubig and Yue used controlled synthetic tasks built from atomic operations. RL produced real pass@128 gains only when the tasks sat at the edge of the model's competence. Transfer to a new context needed sparse but nonzero earlier exposure (at least 1% in their setup); with near-zero exposure, RL failed. At fixed compute, mid-training plus RL beat RL alone.
- In the proposal's preliminary runs, a base model without Stage 1 handled refinement but failed recovery.

**For MENTOR-RL**

- Every behavior Stage 2 needs must appear in Stage 1 at a nonzero rate: each tool, call or no call, retry after a failed or partial result, defer or abstain, revise, and stop. Keep a coverage table per stage.
- Judge the Stage 1 exit checkpoint by pass@k on Stage 2-style tasks, sampled at the temperature RL will use, as well as by greedy accuracy on the gates. A task with pass@k = 0 gives GRPO no signal.
- Set the Stage 2 difficulty bins from measured pass rates. Start where pass@k > 0 but pass@1 is low.

### L2. Seed behaviors, not templates (AGENTS.md 17)

**Evidence**

- Gandhi et al. found that models which already verify, backtrack, set subgoals and chain backward improve under RL, and models that don't plateau. Priming a weaker model with examples of these behaviors made it improve like the stronger one. This held even when the priming solutions were wrong, as long as the behaviors were present.
- Cen et al. (Behavior injection) seeded exploratory and exploitative behaviors into SFT data, and the models gained more from RL. The effect was not sensitive to how densely the behaviors were seeded, as long as the model picked them up.

**For MENTOR-RL**

- The act–tool–verify loop needs four behaviors: verify, retry, revise and abstain. Seed them in Stage 1 rows that actually call for them, such as a failed call, a truncated page or conflicting evidence. Each behavior is then cued by what the row shows (AGENTS.md principle 3).
- Do not add these behaviors as fixed text on every row. That is what the v2 template did, and the leading explanation for v2-nl is that it bled into types that did not need it. Behavior injection's low sensitivity to density supports seeding a behavior in a minority of rows.

### L3. Before RL, the output format must be stable (AGENTS.md 18)

**Evidence**

- Chu et al. found that RL generalizes better than SFT, but SFT was still needed first, because it stabilized the output format that RL then built on.
- DeepSeek-R1-Zero, trained by RL straight from the base model, produced repetitive, hard-to-read output that mixed languages. A small cold-start SFT set before RL fixed this in DeepSeek-R1.
- Zhang et al. (Tool-N1) compared SFT, RL, and SFT-then-RL for function calling. SFT-then-RL did not necessarily beat pure RL. The authors argue that SFT on reasoning distilled from a stronger model tends to produce imitative reasoning that generalizes poorly.

**For MENTOR-RL**

- Valid calls and valid final JSON are the Stage 1 properties that Stage 2 depends on most. Without them, the schema term of every Stage 2 score is zero. v2-nl's roughly 200 broken final answers and 113 length-limit hits are exactly this failure.
- Keep gold reasoning short where the type does not compute (v3 rules). Reasoning is not scored, and long, rigid reasoning targets leave RL less to reshape. Tool-N1 suggests they may also teach imitation.

### L4. Long reasoning has costs (AGENTS.md 21)

**Evidence**

- In OctoThinker, long chain-of-thought data in mid-training deepened reasoning, but it also made responses verbose and RL unstable. The authors conclude that data format matters.
- Yeo et al. found that long-CoT SFT raises the ceiling and makes RL easier. However, reasoning length grows during RL and needs reward shaping to stay stable.
- Li et al. found that the best reasoning length depends on the student's size. Students of 3B or smaller learned better from short traces, and mixing long and short traces helped.

**For MENTOR-RL**

- This supports the v3 rule that length follows the computation.
- In Stage 2, the terminal reward's T/Tmax penalty controls length. A long-reasoning Stage 1 makes that penalty bind harder, so plan for it.
- A length result on gpt-oss-20b may not carry over to 120b. Run the proxy check (AGENTS.md principle 12) before trusting a 20b length screen.

### L5. Off-policy text moves the model, and distance predicts forgetting (AGENTS.md 19)

**Evidence**

- Shenfeld et al. (RL's Razor) found that forgetting tracks how far fine-tuning moves the policy, measured as KL on the new task. On-policy RL settles on the closest solution that works; SFT can move the model arbitrarily far.
- Chen et al. (Retaining by doing) traced RL's resistance to forgetting to its use of on-policy data. KL regularization and the choice of advantage estimator were not the cause. Data regenerated from the model now and then, which is only approximately on-policy, already helped.
- Huan et al. found that off-policy SFT on math shifted the model's internal representations and outputs and lost general skills. On-policy training transferred to other domains.
- Thinking Machines (On-policy distillation) mid-trained Qwen3-8B on internal documents. Knowledge rose, but instruction following (IF-eval) fell from 85% to 45%, or to 79% with 30% chat data mixed in. On-policy distillation from the original model brought it back to 83%. Even SFT on the model's own samples degraded IF-eval at any practical learning rate; the authors attribute this to small sampling errors compounding.

**For MENTOR-RL**

- Stage 1 is ten rounds of off-policy SFT. Each round can erode earlier stages and gpt-oss's general language skills, and Stage 2 needs those skills for readable interpretations and expert preference.
- v2-nl's protected-type drop fits this picture. The English template was far from what the model writes, and moving toward it moved behavior that types share. This is consistent with the bleed explanation; it does not prove it.
- **Cheap check:** the first logged training loss of each S2 run, split by segment if it was logged that way. The S2 design starts every run from the S1 checkpoint. If both runs did, a much higher starting loss on v2-nl reasoning tokens than on v1 shows a larger shift. This is a proposed diagnostic, not yet tested here.
- **Experiment worth a 20b screen:** rejection-sampled self-traces. Sample the current checkpoint on train prompts, keep only rows that the runtime scores fully correct, and train on them. This is approximately on-policy. Compare it with builder-written short reasoning on one family. Rule 6 still holds: every value in a kept row comes from the runtime, because the check rejects any row with a wrong value.
- Keep replay (S2 uses 1% S1 and 0.25% S0 rows), and add a small general-language panel, such as instruction following, that is tracked across stages.
- After Stage 1, on-policy distillation from an earlier checkpoint is an option for restoring general behavior that was lost.

### L6. Keep diversity for exploration (AGENTS.md 20)

**Evidence**

- Li et al. (GEM) found that ordinary cross-entropy SFT reduces output diversity, which hurts any method that samples in order to explore. Their diversity-preserving objective kept accuracy and helped sampling.
- Cui et al. found that RL trades entropy for reward. Entropy drops sharply early in training, and performance levels off once it is spent.
- Yue et al. (L1) found that RL narrows the set of problems a model can solve.

**For MENTOR-RL**

- Shared-prefix branch exploration needs distinct candidates. At the Stage 1 exit, measure tool-choice entropy and the rate of distinct candidates, alongside pass@k.
- Do not train SFT beyond what the gate needs. The proposal's early stopping protects diversity as well as preventing overfitting.
- The proposal monitors tool-use entropy during agent training. Start tracking it at the SFT exit so there is a baseline.

### L7. Learn environment dynamics before RL

**Evidence**

- Su et al. (AgentFounder) argue that post-training a general model makes it learn agent behaviors and match demonstrations at the same time, and that the two goals conflict. A continued-pretraining stage on agentic data first gave them a stronger base.
- Zhang et al. (Early experience) trained agents to predict the next state that follows their own actions, which they call implicit world modeling. Across eight environments, this improved results and out-of-domain generalization over learning from expert data alone. The authors call the signs that it gives later RL a stronger start promising but preliminary.

**For MENTOR-RL**

- This supports Stage 1 as designed: a world-model curriculum before agent RL.
- **Possible addition, proposed for design review:** rows where the model predicts a call's outcome before it sees it (error, empty, truncated, paged or complete), from the request and the visible evidence. These rows train environment dynamics without memorizing graph values (AGENTS.md principle 1).

### L8. Keep step-level rewards

**Evidence:** Zhang, Neubig and Yue found that process-level rewards reduce reward hacking and keep the reasoning faithful.

**For MENTOR-RL:** this supports the proposal's step-level local scores for DPO and the correctness gate that caps mechanistic credit in GRPO.

### Practical note: LoRA capacity

**Evidence:** Schulman et al. (LoRA Without Regret) report five findings:

- LoRA matches full fine-tuning in SFT while its trainable parameters exceed the information in the data. On larger datasets it falls behind.
- Apply LoRA to all layers, especially the MLP and MoE layers; attention-only LoRA underperforms.
- The best LoRA learning rate is about 10× the full fine-tuning rate.
- LoRA tolerates large batches worse than full fine-tuning.
- In RL, LoRA matches full fine-tuning even at rank 1.

**For MENTOR-RL:** the S2 runs use LoRA rank 32 on 120b. Check which modules carry adapters (expert MLPs, or attention only) and what the global batch size is. As Stage 1 grows toward the proposal's ~3M rows, adapter capacity may start to limit SFT. Stage 2 RL is unlikely to need more rank.

## Proposed checks, cheapest first

None of these change a gate or a rule. Every job needs the user to submit it (rule 1).

1. Compare the first logged training loss of S2 v1 and v2-nl, by segment if available (L5). This reads existing logs only.
2. Check the S2 LoRA target modules and global batch size in the run config (practical note). This reads config only.
3. Record pass@k and tool-choice entropy for the leading checkpoint (S2 v1) on protected-type validation rows as a baseline (L1, L6). This needs a job.
4. Add an instruction-following panel to stage evaluations (L5). This needs a job.
5. On gpt-oss-20b, screen rejection-sampled self-traces against builder-written short traces for one family. This pairs with next step 4 in AGENTS.md (L5). It needs jobs.

## Reading list

**Start here, in order**

1. Zhang, Neubig, Yue, *On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models*. ICML 2026. <https://arxiv.org/abs/2512.07783>. Closest in method to the S-curriculum: synthetic tasks built from atomic operations, with traces that can be parsed.
2. Shenfeld, Pari, Agrawal, *RL's Razor: Why Online Reinforcement Learning Forgets Less*. ICLR 2026. <https://arxiv.org/abs/2509.04259>. Explains why SFT forgets more, and gives the KL measure.
3. Wang, Zhou, Li, Liu, *OctoThinker: Mid-training Incentivizes Reinforcement Learning Scaling*. 2025. <https://arxiv.org/abs/2506.20512>. Shows the costs of long chain-of-thought data in mid-training and why data format matters.
4. Gandhi et al., *Cognitive Behaviors that Enable Self-Improving Reasoners*. COLM 2025. <https://arxiv.org/abs/2503.01307>. Shows that behaviors matter more than correct answers when preparing for RL.
5. Lu et al. (Thinking Machines), *On-Policy Distillation*. Blog, Oct 2025. <https://thinkingmachines.ai/blog/on-policy-distillation/>. Covers forgetting after mid-training and how to recover from it.

**Preparing for RL**

- Cen et al., *Behavior Injection: Preparing Language Models for Reinforcement Learning*. NeurIPS 2025. <https://arxiv.org/abs/2505.18917>
- Tu et al., *A Survey on LLM Mid-Training*. 2025. <https://arxiv.org/abs/2510.23081>. Definitions, and the practice of reserving a share of general data.
- DeepSeek-AI, *DeepSeek-R1*. 2025. <https://arxiv.org/abs/2501.12948>. Cold-start SFT before RL.

**What RL adds, and what it costs**

- Yue et al., *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* NeurIPS 2025. <https://arxiv.org/abs/2504.13837>
- Chu et al., *SFT Memorizes, RL Generalizes*. ICML 2025. <https://arxiv.org/abs/2501.17161>
- Cui et al., *The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models*. 2025. <https://arxiv.org/abs/2505.22617>

**Forgetting and on-policy data**

- Chen, Razin, Narasimhan, Chen, *Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting*. ICML 2026. <https://arxiv.org/abs/2510.18874>
- Huan et al., *Does Math Reasoning Improve General LLM Capabilities?* ICML 2026. <https://arxiv.org/abs/2507.00432>
- Li et al., *Preserving Diversity in Supervised Fine-Tuning of Large Language Models* (GEM). ICLR 2025. <https://arxiv.org/abs/2408.16673>

**Reasoning length**

- Yeo et al., *Demystifying Long Chain-of-Thought Reasoning in LLMs*. 2025. <https://arxiv.org/abs/2502.03373>
- Li et al., *Small Models Struggle to Learn from Strong Reasoners*. 2025. <https://arxiv.org/abs/2502.12143>

**Agents and tool use**

- Zhang et al., *Agent Learning via Early Experience*. ICML 2026. <https://arxiv.org/abs/2510.08558>
- Su et al., *Scaling Agents via Continual Pre-training* (AgentFounder). ICLR 2026. <https://arxiv.org/abs/2509.13310>
- Zhang et al., *Nemotron-Research-Tool-N1*. ICLR 2026. <https://arxiv.org/abs/2505.00024>

**Practical**

- Schulman et al. (Thinking Machines), *LoRA Without Regret*. Blog, Sep 2025. <https://thinkingmachines.ai/blog/lora/>
