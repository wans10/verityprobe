# P0 同厂商替换离线留出评测

`benchmarks.p0_holdout` 是不联网的研究评测。它读取安装包内的 V3 签名统计，把每款模型每道标准短答的 10 条记录随机拆成 5 条参考和 5 条留出样本。留出样本的标签只用于评测计分，候选计算本身看不到实际来源。

评测覆盖三家厂商的 18 个有向同厂商替换方向，另有 12 个同型号阴性对照和每个厂商 6 组只改两道题的局部变化压力测试。每轮每侧 90 条短答，`requests` 固定为 0。`--check` 只检查评测结构和安全不变量，不把合成数据的检出率当成线上保证。

```bash
uv run --offline python -m benchmarks.p0_holdout --rounds 100 --seed 20270102 --check
```

当前基线使用 100 轮固定种子。完整替换的方向提示率如下，箭头左边是声明型号，右边是留出样本来源。

| 厂商 | 方向 | 提示 |
|---|---|---:|
| Claude | Fable 5.2 → Opus 5.6 | 99 / 100 |
| Claude | Fable 5.2 → Sonnet 5.6 | 96 / 100 |
| Claude | Fable 5.2 → Haiku 5.5 | 91 / 100 |
| Claude | Opus 5.6 → Sonnet 5.6 | 94 / 100 |
| Claude | Opus 5.6 → Haiku 5.5 | 98 / 100 |
| Claude | Sonnet 5.6 → Haiku 5.5 | 97 / 100 |
| GPT | Astra → Sol | 88 / 100 |
| GPT | Astra → Terra | 94 / 100 |
| GPT | Astra → Luna | 89 / 100 |
| GPT | Sol → Terra | 94 / 100 |
| GPT | Sol → Luna | 92 / 100 |
| GPT | Terra → Luna | 28 / 100 |
| Gemini | Carbon → Neon | 75 / 100 |
| Gemini | Carbon → Helium | 5 / 100 |
| Gemini | Carbon → Hydrogen | 76 / 100 |
| Gemini | Neon → Helium | 2 / 100 |
| Gemini | Neon → Hydrogen | 85 / 100 |
| Gemini | Helium → Hydrogen | 30 / 100 |

这些数字只描述当前签名统计在同一来源、同一版本、独立拆分下的实验表现。它们不能代表真实中转站的准确率，也不能证明某个请求的底层权重。Gemini 的 Carbon、Neon、Helium 近邻方向和 GPT Terra → Luna 仍然是低检出或方向不稳定的研究问题。局部两题压力测试只用于防止把少量题目变化升级为方向提示，若未来该不变量失败，CI 会停止。

两个 Claude 5.5 版本目前没有 V3 独立基准，因此版本替换仍列为未覆盖。脚本不调用 API、不写入指纹库，也不改变线上判定。
