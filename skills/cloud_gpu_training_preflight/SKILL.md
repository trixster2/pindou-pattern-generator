# Cloud GPU Training Runs

## Settle data fidelity and scale first

- State the training target and the data fidelity it needs before building a dataset. Offer real, openly licensed, user supplied and synthetic routes as distinct choices when they differ in quality, and never quietly substitute synthetic data for the real data the user asked for.

- Check the license and consent basis of every data source before downloading or generating labels. Keep a source list with pairing quality and permitted use when the best data cannot be collected directly.

- Show the compute math before committing to a run size. Multiply samples per epoch by epochs, divide by a stated throughput assumption for the target GPU, and compare the result with the platform quota and the single session limit.

- Label every runtime and speedup figure as an estimate until a real epoch has been timed. Recalibrate the plan from the first measured epoch time instead of defending the estimate.

- Shrink the run by method before asking for more compute. Consider a frozen backbone with cached features, a smaller first stage model, curriculum ordering from cheap to expensive inputs, larger batches, mixed precision and less frequent evaluation, and state what each choice costs in quality.

## Audit the package before any instance starts

- Align the dataset and the training code field by field. Check sample schema, label indices and ranges, mask lengths, image paths, conditioning dimensions and the exact filtering the code applies to each split.

- Verify the split actually separates sources. Confirm training and validation share no source item, augmented copies stay with their source, and the training code reads the split field rather than training on validation rows.

- Cross-check every entry point against the others. Compare model code, training script, notebook embedded code, run guide commands and default arguments so a fix in one place cannot leave a stale copy in another.

- Trace scheduler, early stopping, EMA and checkpoint resume as one system. Confirm total step counts match the sampler, resumed runs restore optimizer and scheduler state, and the weights used for evaluation are the weights saved as best.

- Run the cheapest checks that can fail locally. Compile every script and notebook code cell, validate notebook JSON, load a few real samples through the dataset class, and run one tiny forward and backward pass when the local environment allows it.

- List known limitations and untested paths in the delivery note. Separate verified facts from estimates, and fix or explicitly accept each known bug before asking the user to start a metered instance.

- Plan storage around the platform limits. Keep large downloads and extraction out of small temporary folders, write checkpoints to persistent storage, and set checkpoint frequency so a session cutoff loses little work.

## Open the notebook platform without friction

- Use a desktop layout for notebook and GPU console sites from the start. Mobile layouts can hide notebook controls or refuse to run, and switching mid flow can drop the login state.

- Confirm how the account actually signs in before presenting a password card. Ask whether the account uses a password, a text message code, a QR scan or a linked provider when the record is unclear, because an account created by text message code may have no password at all.

- Treat a login in one browser window as no promise about another window. Recheck the signed in account name on the console page itself before reporting access as ready.

- Call the user in only for steps only they can do, such as verification codes, real name checks and payment. Do the navigation, quota reading and setup checks first so each interruption carries one clear ask.

- Read quota, session length, GPU model and image from the live console page, and verify the GPU again after start. Page banners and tables can disagree, so report the discrepancy instead of picking one silently.

- Leave the instance stopped until the audited package is uploaded and ready. Starting early burns quota on idle time and on bugs a local audit would have caught.

## Run, measure and report

- Brief the browser task with reporting milestones before the run starts. Require a report at start, at the first finished epoch, when the first checkpoint lands, at every stage change in a chained run, and at finish or failure, each with the terminal log lines copied verbatim rather than summarized from memory.

- Keep the notebook session visibly active while a run depends on it. Check whether the platform stops instances after browser inactivity, and confirm process state after any gap instead of assuming the run survived it.

- Watch the first epoch and the first checkpoint before calling the run healthy. Confirm loss moves, evaluation runs on the held out split, and a checkpoint file lands in persistent storage.

- Answer a status question from fresh terminal evidence. Send the same browser task to screenshot the terminal and run the log tail, process check and checkpoint listing, then answer with the epoch, metric, elapsed time, checkpoint size and remaining quota or session time those outputs show.

- Never answer a status question with only a claim that work is still running. When fresh evidence has not returned yet, give the last verified numbers with the time they were read and say exactly which check is now in flight.

- Read numbers from the log file itself when a screenshot is ambiguous. Screenshot reading can turn punctuation into a sign or drop a digit, so confirm any surprising value against the copied log text before reporting it.

- Report progress in measured units. Give epoch time, samples per second, quota consumed and the recalibrated finish estimate, and name what remains unverified.

- Download finished weights and logs before the session ends and verify what arrived. Check file sizes against the remote listing, and split a large archive into smaller parts when a browser download of the whole file does not start.

- Stop and fix rather than restarting blindly when a run fails. Read the first real error, check whether a checkpoint already took effect, and change one thing at a time so the next failure is informative.

## Evaluate weights and keep versions straight

- Register every weight version as it is produced. Record its name, base weight, training data, input size, date, measured metrics and whether it is experimental or live, plus which deployed page loads it.

- Verify the deployed page actually loads the version claimed for it. Read the served asset name or version marker on the live page instead of trusting the deploy note, and never swap a live weight silently.

- Evaluate through the same pipeline the product uses. Include the post-processing layers the product applies, such as foreground or background handling, and label any raw model output as raw so a missing layer is not mistaken for a model regression.

- Judge a run by the visual success criterion and the metric together. State both verdicts when they disagree, and name the failure mode the images show instead of declaring a win or loss from the metric alone.

- Show the effect without asking for routine confirmation. Loading the user's own weights to run an evaluation they asked for needs no extra approval step before the result is shown.

- Make comparison images readable on a phone before sending them. Use few panels per image, large labels and enlarged crops of the detail being judged, and split the image when its text would shrink below reading size.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Websites

- [Kaggle](https://www.kaggle.com/) for free GPU notebooks. Carry the chosen account sign in method into `browser.browse` and verify current quota, session limits and any phone verification requirement on the live page.

- [ModelScope](https://www.modelscope.cn/my/mynotebook) for its free GPU notebook console. Carry the chosen account sign in method into `browser.browse`, use a desktop layout, and verify remaining quota and single session length on the live page.

## Alternatives for better results

- Run a short pipeline validation stage before the main training. It proves data, code and checkpointing end to end for a fraction of the quota and gives measured timing for the real plan.

- Generate teacher labels from openly licensed real inputs when human labelled pairs are scarce. It keeps input distribution real while labels stay clean and uniform, and its limits should be stated beside the dataset.

- Keep a fixed small test set and a failure taxonomy across runs. Comparable numbers and named failure modes make each run teach something instead of only producing a score.
