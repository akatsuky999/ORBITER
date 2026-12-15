## **(AAAI'27) ORBITER: Conflict-Aware Decision-Making for Agentic Last-Mile Delivery**

This repository contains the code for our AAAI 2027 paper introducing **ORBITER**, a conflict-aware agent that predicts which order a courier will serve next in last-mile delivery.

```bibtex
@inproceedings{li2027orbiter,
  title     = {{ORBITER}: Conflict-Aware Decision-Making for Agentic Last-Mile Delivery},
  author    = {Mingzhao Li and Chenxi Liu and Yan Zhao and Hao Miao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Abstract

Last-mile delivery aims to handle dynamically arriving orders with couriers while modeling complex spatial and temporal correlations. Recent learning-based methods model spatiotemporal dependencies among orders to predict courier service sequences, but leave next-order decision making unexplained. Describing the current delivery state in language allows LLMs to reason explicitly about the spatial, temporal, and behavioral cues behind an individual decision. As direct predictors, however, LLMs remain sensitive to task presentation and often produce unreliable decisions. To address these challenges, we introduce **ORBITER**, an agentic **O**rder A**rbiter** for next-order decision-making in last-mile delivery. ORBITER models courier service through decision points, each containing the courier's spatiotemporal state and visible orders and exposing local trade-offs for modeling and verification. Fixed proposers rank the candidates, and a structured report identifies where their rankings disagree. The LLM uses task-specific tools to gather evidence on the leading alternatives, while an independent critic checks the resulting decision against that evidence. We conduct extensive evaluations on data in four cities, where ORBITER outperforms existing state-of-the-art baselines by up to 9.2% on average showing its effectiveness.

![ORBITER framework](assets/framework.png)

## Dependencies

* Python >= 3.10
* PyTorch >= 2.6
* OpenAI Python SDK >= 1.90

```bash
python -m pip install -r requirements.txt
```

## Datasets

We use the pickup subset (LaDe-P) of [LaDe on Hugging Face](https://huggingface.co/datasets/Cainiao-AI/LaDe).

## Acknowledgments

We thank the Cainiao team for releasing LaDe and the authors of [DeepRoute](https://github.com/wenhaomin/LaDe/tree/master/route_prediction/algorithm/deeproute), [Graph2Route](https://github.com/wenhaomin/graph2route), [DRL4Route](https://github.com/maoxiaowei97/DRL4Route), [MRGRP](https://github.com/tsinghua-fib-lab/MGRoute), [LLM-Mob](https://github.com/xlwang233/LLM-Mob), [LLM-Move](https://github.com/LLMMove/LLMMove), and [AgentMove](https://github.com/tsinghua-fib-lab/AgentMove) for sharing their code.
