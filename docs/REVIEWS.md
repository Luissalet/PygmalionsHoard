# The reviewer

A small predictor learned from the reviews that the agents of the family wrote on the hub's board: given a delivery (a task, what its author says, its commits and their changes), how likely it is that the review asks for changes, and why. It answers before a large model spends time on the review. It leaves a note; it never blocks a delivery nor replaces a verdict.

Code: `pygmalion_hoard/reviews/`. Screen: **Revisor** in Training. Tools: `reviews_build`, `reviews_score`, `reviews_train`, `reviews_report`, `reviews_view`, `reviews_serve`, `reviews_predict`, `reviews_forget`.

## Data

`reviews_build` opens the board's database read-only (`reviews.board`; when it is empty, the one of the hub installed beside this app), and reads the commits each delivery cites from the local repositories (`reviews.repos`: repositories or folders of repositories, one `git log` per repository, bounded per file and per commit). Hashes from before a history rewrite are looked up in the map `git filter-repo` leaves. The changes are cached in `<data>/reviews/diffs.jsonl.gz`; a cache made on another computer can be passed in `diffs`.

One record is one delivery: a task and a submission revision.

- **What a system reads** is only what existed when the delivery was made. The task is taken as it was at that moment (its edits are replayed), earlier rounds of the same task are included with their verdict, and the rates of an author, a repository or a reviewer count only verdicts already written. The review being predicted and anything said after the delivery stay out.
- **The answer** is 1 when any review of that revision asked for changes.
- **Parts** follow the calendar: the oldest deliveries teach, the next ones choose settings, the newest measure. A task never appears in two parts, and what was still undecided when a part ends is dropped from it.
- **Trust.** Approvals that are a formula, a couple of words, or one of a batch (five or more by the same reviewer in five minutes) are marked as routine. They weigh 0.3 when learning and stay in the measurement.

Everything is kept in `<data>/reviews/`. The texts are private work: they never go to git nor to another computer by themselves.

## Systems

| Kind | What it is |
| --- | --- |
| constant | Always the share of changes seen when learning |
| numbers | A logistic regression on what can be counted: size of the change, tests, documents, revision, earlier rounds, words such as «pendiente», and the running rates of author, repository and reviewer; also without those rates |
| vectors | The text of the delivery as a vector of a local embedding model, and a logistic regression on it |
| model | A language model, plain or with an adapter trained by `reviews_train`; the answer is the probability of one letter against the other |
| server | Any chat server, on all the deliveries or on a fixed sample. `mode=letters` reads the probability of each answer; `mode=number` lets the model think and write its estimate, for servers without log-probabilities |
| blend | Several of the above as one, fitted on the validation part |

`reviews_train` starts an ordinary LoRA run with the settings of a one-letter answer: the loss is taken per record (`loss_by=example`) so a letter weighs as much as a paragraph, most of it falls on the letter (`answer_share`), the evaluation measures how well the letter ranks the records (`choices`) and the best adapter is kept (`keep_best`). These are options of `train_start` for any dataset.

## Measuring

`reviews_report` hands the answers to the evaluation module (`verdict_compare`). Calibration and threshold come from the validation part; the test part is measured once. It gives the area under the ROC curve, average precision, precision, recall, share of warnings, calibration and the figures per repository, with 95 % intervals that resample whole tasks, and the paired difference with the baseline. The ranking is also given without the routine approvals, which are easier to guess and say little about the work. A system beats the baseline only when the whole interval of that difference is on its side.

## Answering about new deliveries

`reviews_serve` chooses a system of the last comparison. `reviews_predict` reads the delivery from the board with the same code that made the training records, so what it sees in use is what it saw when it was measured. The numbers answer on the CPU, without a model. A trained reviewer answers through a server that returns log-probabilities (`reviews.model_url`): merge the adapter, convert and quantize it, publish it as a llama.cpp server (`publish_llama`) and start it from the hub. The hub asks when a delivery arrives and, if it is flagged, leaves the note in the task's thread.

Every answer is kept in `<data>/reviews/answers.jsonl` and compared with the verdict that came afterwards (`in_use` in `reviews_view`). A delivery whose reviewer could read a note is marked `noted` when the reviews are read again: that verdict is not independent of the prediction.
