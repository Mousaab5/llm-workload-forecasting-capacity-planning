# BurstGPT | Capacity planning under bursty demand

**Decision.** Take forecast-driven allocation into a shadow pilot. Across the final 3,455 five-minute intervals (300,438 logged requests), it used 577.50 modeled GPU-hours versus 863.75 for fixed capacity. That is 286.25 GPU-hours (33.1%) less, with five intervals over capacity versus four. The business decision depends on the cost and severity of overload and the feasibility of resizing on time.

## Reproduce the case

From the repository root, run:

```sh
python -m pip install -r requirements.txt
python src/forecasting.py
python -m streamlit run app.py
```

The replay reads the bundled data/raw/BurstGPT_1.csv and writes data/processed/holdout.csv and benchmarks.csv. The dashboard uses these two outputs. The existing notebook and other processed files are historical exploratory work. Docker Compose serves the dashboard on port 8502 using the checked-in replay outputs.

## Evidence and method

Each raw row contributes one logged request. Pool all models and log types, sum the request and response tokens, and group elapsed seconds into five-minute bins. Treat internal empty bins as zero recorded arrivals and discard the boundary bins because their exposure is uncertain. Missing telemetry would violate the zero-arrival assumption.

Predict demand in one five-minute bin from observations through the bin ending 15 minutes before the target bin ends. This gives ten minutes from observing the last input to the target bin starting. Features use the latest available observation, its trailing hourly mean, and demand in the corresponding bin one day earlier.

After warm-up, split time in order into approximately 60% training, 20% validation and 20% test. Exclude three boundary bins from fitting and validation scoring to respect forecast timing. Fit linear regression on training data and choose the lowest validation mean absolute error independently for each workload. Persistence won all three selections. On test, its errors averaged 93.33 requests, 27,264 input tokens and 2,097 output tokens per interval. Regression achieved 90.39 requests on test. Switching based on that result would spend the holdout on model selection.

## Capacity assumptions

Size prefill and decode separately. Divide predicted tokens by five-minute capacity at target load, round up and keep at least one GPU per pool. The default scenario assumes 2,000 input and 200 output tokens per second per GPU and an 80% target load. Fixed capacity applies the same rule to each pool's historical 95th-percentile demand before the holdout. Count a window once when observed demand in either pool exceeds installed capacity at full throughput.

## Interview defense

For a live demo, ask the interviewer to play the service owner. On the full trace with default throughput, allow nine overloaded intervals, then five, then four. The lowest-allocation candidate changes from two fixed GPUs to forecast-driven scaling to fixed historical P95. Ask which change they would fund and what they would need to know about the users affected. Open one overloaded interval together to inspect which token pool ran out of capacity.

The proposed client pilot brings product, design, engineering and finance into the same decision. Product and design establish acceptable waiting times with users. Engineering measures peak latency and scale-up delay on the intended hardware. Finance compares actual billed usage. The service owner reviews those results before expanding the pilot and hands the operating procedure to the on-call team. This workflow reflects BCG X’s public emphasis on multidisciplinary delivery and transferring capabilities to clients. [BCG X overview](https://www.bcg.com/x/)

- **Where did the savings come from?** The fixed policy keeps three GPUs allocated throughout the holdout. Forecast sizing averages just over two. GPU-hours quantify allocation under these assumptions. Billing granularity, commitments and startup overhead determine the cash impact.
- **How much does forecasting itself contribute?** The headline compares two allocation policies. It does not isolate the benefit of predictive skill from the benefit of running fewer GPUs. The fixed two-GPU control used 575.83 GPU-hours with nine overload windows. Forecast scaling spent an extra 1.67 GPU-hours and reduced the count to five.
- **What could invalidate the result?** Five-minute totals hide within-window bursts. Aggregate token counts omit model-specific throughput, memory constraints, batching and queue dynamics. Overload counts cannot establish a latency service level.
- **What would you measure before rollout?** Replay per-request arrivals against measured hardware throughput and provisioning delays. Compare GPU-hours, time to first token and inter-token latency against agreed service targets, especially during peak periods.
