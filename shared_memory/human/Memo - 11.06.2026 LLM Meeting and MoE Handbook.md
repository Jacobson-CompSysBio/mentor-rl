# **11.06.2026 LLM Meeting and MoE Handbook**

## **Meeting Notes and Reflections**

	In Friday’s meeting, we covered the Memo that I wrote and Dan’s feedback to it. This meeting set the standard for future communication on the MENTOR-RL project; we should supplement verbal updates with written follow-ups. Writing stimulates brainstorming and understanding while allowing us to deliver a clear and concise breakdown of the topics we discuss.

	The first topic we covered was the risk of overfitting from developing around a single seen gate. While the model’s weights are reinitialized during each run on a corpus version, we still run the risk of overfitting by biasing our corpus improvements towards this seen gate and MENTOR-RL’s results on it. If the gate doesn’t adequately cover the question space, we could be making the distributional mismatch between training and production inadvertently worse. The fix for this issue is simple: create an “outer fold” for testing each gate, and don’t run evaluate it until our “inner fold” (the data we’ve been using as a test set so far) passes the curriculum gate. In this way, we can still get signal from gate scores, but we will also have confidence that seen and unseen distributions match each other.

	Next, we covered the protocol for using LLMs to help improve reasoning traces. I will elaborate on my process using LLMs here. The technique that’s been working for me is analyzing the question classes that don’t pass the gate for a given training run, and then working with an LLM to write more detailed reasoning traces for these samples. I’ve been using either Codex or Claude Code to help rewrite the traces, and I keep a markdown document for each corpus stage with a single exemplar for each question type (such as S1.1.1 or S2.13.15). Then, I can use these tools to apply the reasoning template to a “corpus builder” python file, which converts the reasoning templates into a pre-specified number of systematically generated examples following the template. Additionally, the visualization tool that I’ve developed has allowed me to see the differences between edited question traces, sort by which traces perform poorly, and provide a breakdown view of gate performance by question type. This tool will be useful for iterating more quickly and getting an overview of performance in the future.

	Finally, we discussed techniques to iterate more quickly as corpus size expands. The two most beneficial were using a standard reasoning template and targeted improvements for negative examples. We can create a standard reasoning template by breaking down reasoning into its component parts: reasoning about the question asked, the continuation decision, prior context, and ambiguity. Then, after developing templates for each of these component parts, we can combine them based on what each question requires. This reduces the need for a bespoke reasoning trace for each question subtype, and instead lets us develop each component and combine them. Using the question viewer that I’ve developed, we can sort question types to find those that failed the inner gate, and then focus our attention on improving them, while leaving passing questions alone. Once again, this will limit our focus to questions that need the most improvement.

	In terms of deliverables, we outlined several tasks for next week and future development. The first deliverable is this document, and in general, a closer line of written communication so that we have our future discussions in writing. Second, we can write an [AGENTS.md](http://AGENTS.md) file for the MENTOR-RL repo to aid in LLM-assisted code development, and begin to use LLMs more heavily to develop pre-submission smoke tests and checks to avoid errors on large runs. Third, we will implement an outer, sealed test set for each stage that is untouched until our inner test set passes its gate. 

## **MoE Handbook Notes and Reflections**

	The MoE handbook and summary document provided some interesting information to discuss. I think that the added diagnostics could be a good start for exploring possible failure cases, and these topics will become even more important when we begin the RL phase.

	Regarding Lesson 1, I agree that added loss tracking for MoE routing and load balancing is important. This is something that we’ve done for the GxE project, and it should be relatively quick to add in our MENTOR-RL training pipeline. I’ll add the three loss signals that you suggested to the codebase, and we can discuss potential issues based on how the routing stats look.

	For Lesson 2, I also agree that load balancing may be necessary, depending on the stats that we see after tracking router performance. I’ve added load balancing losses in the GxE project before, so I have some experience with implementing and interpreting them, but I’m also open to different approaches. This lesson will depend on what we find in lesson 1\.

Lesson 3 is interesting, because as mentioned in the summary document, there may be frontier-specific issues that we should be wary of. We’re currently using bf16 precision, which is recommended by the frontier docs. Changing precision can be done, and I understand the risk of quantizing back to MXFP4 after training. I think this is another area where evaluation will help – we can directly compare performance of MXFP4 models and BF16 models to see if there’s a significant performance difference. In think that this topic will become more important during the RL stage as well, where gradient updates can be more unstable.

	I wasn’t aware of the GRPO pitfalls described in Lesson 4, but they make sense, given how unstable RL can be. Once again, tracking routing stats will let us understand if there’s an issue during RL, and then we can use the strategies outlined here to fix it. I agree that small smoke-test runs will be valuable before we implement large-scale training, and that intuition aligns with how we’re thinking about Mid-Training now (using LLMs to build better preflight tests).

	Lesson 5 is a good reminder about determinism; I will double-check the seeding strategy in our MENTOR-RL repository. Determinism during training is crucial for reproducibility and reporting. 

	Finally, I’ll double-check that no routing is being dropped. This seems like a quick fix, but could have implications on downstream training.

	In terms of next steps, I will add routing tracking to our WandB logs, ensure determinism in training, and discuss with John about serving/evaluating a quantized model vs. a BF16 model. Then, based on the router statistics, we can implement targeted fixes based on the lessons learned.

	  
	  
	  
	  
