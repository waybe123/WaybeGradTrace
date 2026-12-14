# Monitoring contract

GradTracer(model, sample_every=1, layers=("*",), low=1e-7, high=100, imbalance=1000, repeat=3, callback=None, warnings=False, stop=False, drift=True) is a context manager. Alternatively start() and close() in finally. Filters are case-sensitive glob patterns over named_modules, with <root> for the model. Direct parameters are counted once. Use one tracer per loop.

Call begin(optimizer_step, microbatch_index) before every forward. Sampling uses the optimizer index modulo sample_every, including zero. Forward hooks observe tensor outputs only. Persistently silent ReLU warnings use repeated observations of the whole layer or dimension-1 channels for batched data. Silence on the observed data cannot establish permanent neuron death.

Call record_gradients(loss=loss) after accumulation, before zeroing gradients. For AMP, label earlier observations scaled=True and call scaler.unscale_(optimizer) once before recording unscaled values. Call again with stage="post_clip" after clipping. Missing gradients have separate records. Global norm covers selected parameters. Compare within the same stage. Threshold events are heuristics affected by architecture, initialization, optimizer and scaling. Scaled observations suppress magnitude warnings.

stats(tensor) reduces dense real tensors in float32 with population standard deviation over finite elements. Counts refer to all elements. Non-finite norms and undefined ratios become JSON null. before_step() snapshots selected trainable parameters. after_step() releases the snapshot and measures L2 update, previous weight norm, update/weight and its inverse. Call these around a single optimizer update. Disable copies with drift=False or narrow layers. Intermediates can exceed the size of an individual layer. Sparse, sharded and complex tensors are outside scope.

Rows are CPU scalars and metadata. Export then clear tracer.rows periodically for long runs. Optional warnings use the package logger. callback receives an event dictionary. stop=True raises FloatingPointError on a detected non-finite event. No optimizer changes or rollback. Summary maxima combine stages, so inspect JSON for stage comparisons.

Use gradtrace inspect run.json, summarize run.json, compare a.json b.json or report run.json out.md. Other extensions are .csv, .json and .png (install plots). The chart histogram displays activation means across observations. Reports should come from trusted sources. Inspect CSV as data and disable spreadsheet formula evaluation.
