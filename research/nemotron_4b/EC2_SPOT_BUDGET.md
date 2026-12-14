# Spot cost for the registered 4B tuning study

AWS EC2 Linux/UNIX Spot Price History, sampled December 14, 2026 at approximately 02:10 Pacific. These are USD per **eight-GPU instance-hour**. Each cell shows the lowest current quote and its account-specific AZ, followed by the highest quote in that region. A quote is evidence of a price and the regional quota is an entitlement. Capacity is established by an accepted allocation. [AWS API semantics](https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_DescribeSpotPriceHistory.html)

| Instance | Northern Virginia | Oregon |
|---|---|---|
| p6-b300.48xlarge · preferred | $57.59 (1b) – $57.70 | $53.50 (2b) – $54.27 |
| p5en.48xlarge · fallback | $35.64 (1d) – $38.97 | $31.25 (2c) – $35.21 |
| p6-b200.48xlarge | $72.51 (1d) | $41.43 (2b) – $66.79 |
| p5e.48xlarge | $25.43 (1e) – $26.55 | $32.65 (2c) |
| p5.48xlarge | $20.00 (1c) – $37.38 | $22.68 (2a) – $24.43 |

Refresh for each region with the same account profile. Subnet, EBS volume and launch template must support the chosen AZ. The registered tuning, development and full-training manifests were verified by digest in us-east-1. Include transfer or replication cost when selecting Oregon. The observed P-family Spot vCPU quota was 768 in each region. Each of these hosts requires 192 vCPUs.

```bash
aws ec2 describe-spot-price-history --region us-west-2 \
  --instance-types p5.48xlarge p5e.48xlarge p5en.48xlarge p6-b200.48xlarge p6-b300.48xlarge \
  --product-descriptions 'Linux/UNIX' --start-time "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  --query 'SpotPriceHistory[].[InstanceType,AvailabilityZone,SpotPrice,Timestamp]' --output table
```

## How much work is being priced

The 50,000 actual rows in the immutable tuning Parquet sum to **243,957,025 input tokens**. One tied trial presents **487,914,050 token-views**. Forty two-view MEFTune trials plus three one-view NEFTune trials and one plain trial present **20,492,390,100 token-views**. The final one-pass refit on the full mixture is a separate job. [Roster manifest](memberships/manifest.json) · [Search grid](../../configs/sweeps/nemotron_4b.yaml)

For planning, assume **30,000 token-views/s on B300** (sensitivity 15,000–60,000) and **18,000 on P5en** (10,000–35,000) across the whole node. These estimates assume low utilization of peak tensor throughput for this 4B, microbatch-one workload with two CE passes, a chunked full-vocabulary output head and variable document lengths. JSD, calibration, the Blackwell SDPA path and the Hopper FA3 path can have different overheads. No run on either GPU measured these speeds. Use the first registered candidate’s output to replace the assumptions. Divide cumulative physical token-views by elapsed time including saves, then separately account for generation, CPU stages and downtime.

| Work at lowest Oregon quote | One MEFTune fit | All 44 fits | All 44 fits, speed sensitivity |
|---|---:|---:|---:|
| B300 | 4.52 h, 36 GPU-h, $242 | 190 node-h, 1,518 GPU-h, $10,151 | 759–3,036 GPU-h, $5,076–$20,302 |
| P5en | 7.53 h, 60 GPU-h, $235 | 316 node-h, 2,530 GPU-h, $9,881 | 1,301–4,554 GPU-h, $5,082–$17,787 |

Instance-hours = token-views ÷ node-wide token-views/s ÷ 3,600. Multiply by eight for GPU-hours or by the per-instance Spot quote for dollars. The full-grid calculation uses the same token-view rate across arms for estimation.

**Post-fit development decoding adds billed time.** As an illustration, 512 prompts × 2,048 generated tokens at 400 generated tokens/s across the node adds 0.73 node-hours per trial, or 32 hours/256 GPU-hours for 44 trials. At the central fit assumptions this brings tuning plus decoding to **about $11,865 on B300 or $10,883 on P5en**, before preparation, grading, checkpoints beyond the assumed throughput, downtime, storage and transfers. The 2,048 tokens are an assumed mean. The registered generation cap is 16,384. Actual completion length and single-prompt decoding speed drive this component.

**Placement decision.** At the lowest quotes within Oregon, B300 needs **1.71× P5en’s end-to-end throughput** to be cheaper, or **1.62×** at the Virginia lows. Use P5en as the lower-cost working assumption. B300 is the preferred time-to-result target and has more memory per device. Their central fit-only cost estimates are within 3%. The observed ranges overlap substantially. Record USD per million original tokens and time per scored trial using the actual AZ price and billed time. Keep all arms in a comparison on the same qualified profile. The other three instance types are price references outside the configured fallback order.
