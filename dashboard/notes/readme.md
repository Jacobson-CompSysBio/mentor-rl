## How to read this dashboard

This dashboard shows the training data for each stage of the world-model
curriculum: what the model is asked, the reasoning and answers it is trained
to give, how each version of a stage's data changed, and how a model trained
on a version scored on held-out questions. Open a stage above. A stage drawn
with a dashed outline has no data yet.

### Terms

- **Stage** (S0, S1, S2, …): one step of the curriculum. A stage has to pass
  its evaluation before the next stage builds on it.
- **Family** (S2.8): a group of related questions within a stage, such as
  degree and hubness.
- **Question type** (S2.8.16): one question design from the stage's catalog.
  Accuracy is reported for each type.
- **Version** (v1, v2, …): one build of a stage's training data. Every
  version is kept, so any two can be compared. The stage page leads with the
  version marked *current*.
- **Trace**: one training example, laid out as a conversation: the request,
  the model's reasoning (*thinking*), any tool calls and their results, and
  the final answer.
- **Gold trace**: the example shown for each outcome of a question type. It
  is the first training row for each combination of tool calls, status,
  decision, and blocked reason. When two versions are compared and that row
  is new in the newer one, the first row of the same outcome that both
  versions have and that changed is shown instead, so its changes can be
  marked. The page
  shows gold traces, not every row, but its counts of edited rows cover every
  training row.
- **Structured accuracy**: the share of held-out test questions whose
  structured answer is right. That means fields such as the status, the
  result, and the decision to stop or continue. The free-text summary in an
  answer is never scored.
- **Gate**: the pass mark a version's overall rate must reach. Report-only
  runs set no pass mark. Rates for single question types help diagnose
  problems; they are not pass marks.
- **± (standard error)**: how much a rate could move by chance, depending on
  which test questions the panel happened to draw. It is √(p(1−p)/n) for a rate
  p over n test rows, and the charts draw it as thin whiskers. Over a whole
  stage's test panel it is a fraction of a point. For one question type, with
  64 test rows, it can be 6 points. A change smaller than about two standard
  errors may be chance. The standard error says nothing about how much a second
  training run would differ, and at 0% or 100% it is 0, which understates the
  uncertainty when there are few rows.

### The tabs on a stage page

- **Compare versions** puts two versions side by side, older on the left;
  pick them at the top. Tiles count the gold traces and training rows that
  changed, confirm whether the held-out questions stayed the same, and give
  each version's accuracy. Below them, each changed question type lists its
  gold traces. Open one to read it turn by turn: removed words are red and
  struck through, added words are green. Faded turns marked *in context,
  masked* are earlier turns the model sees but is not trained to write.
  *Show unchanged* adds the types that did not change, and the order menu
  sorts types by accuracy. A stage with only one version shows its traces
  instead.
- **Versions** charts one rate for every version that has an evaluation, with
  the gate's pass mark as a dashed line. Its table lists each version's
  change, size, and gate result; open a change to read its full description.
- **Question types** plots each type's accuracy in one version as a blue dot
  with standard-error whiskers, another version as a lighter orange dot, and a
  histogram of how those accuracies spread.
  Below that, every family and question type is described, with its row
  counts.
- **Models**, when a stage has trained models, charts every model's
  structured accuracy, grouped by the data version it trained on, and lists
  its run, gate result, and W&B link. Below that, one version's accuracy by
  question type puts every model in the same chart: each type has one lane
  per model, in the legend's order and color. Rates compare directly only
  within a version, and only between runs the table does not flag.
- **Failures**, when a stage has it, shows where the current version's
  held-out answers go wrong: by answer field, by kind of error, and by
  question type, with example rows.
- **Tools** describes each tool the model can call, its inputs, and what it
  returns.
- **Raw data sources** lists every source file the stage's data is built
  from, with its SHA-256 fingerprint.

### Change labels on a trace

- **identical**: the row is the same in both versions.
- **edited**: the same row, matched by its row ID, changed; the changed words
  are marked.
- **regenerated**: the two versions share no edited row for this outcome, so
  the newer version's row is a different question. Both rows are shown,
  without marked words.
- **added** or **removed**: the outcome appears in only one of the two
  versions.

### Reading results with care

- Two evaluations compare directly only when they used the same test
  questions, gate profile, history policy, and answer key. Where they differ,
  the page says so; read those numbers as context, not as the effect of the
  data change.
- A newer version does not always score higher, so check its evaluation.
- A new version is a new training run, so question types whose data did not
  change can still move. The Compare tab lists those types separately, so
  that not every gain is credited to the changed data.
- The validation and test questions are kept apart from the training data.
  The Compare tab shows whether they stayed the same between two versions.

### Tips

- Hover over or tab to a bar, column, or row to see its exact numbers. *Show as table* under
  each chart gives the same numbers as a table.
- When the browser allows it, the address bar names the view you are on (a
  tab, a pair of versions, or a question type), so you can copy it to share
  that view. In the single-file copy of the dashboard, a stage opens as
  `?stage=S2`.
- The download buttons save gold traces as Markdown, for reading, or as JSON,
  one training row per line.
