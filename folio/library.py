"""Locally curated transcriptions. Every number has a page locator.
Authors are abbreviated for papers with more than four contributors.
"""

from .models import Paper


def note(reference, page, year, authors, title, description, *rows):
    return Paper(
        id=reference,
        title=title,
        year=year,
        authors=authors,
        url=f"https://arxiv.org/pdf/{reference}#page={page}",
        abstract=description + "\n" + "\n".join(rows),
    )


LIBRARY = [
    note(
        "1512.03385",
        1,
        2015,
        ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"],
        "Deep Residual Learning for Image Recognition",
        "Abstract · The reported error is for an ensemble, not an individual classifier.",
        "ResNet ensemble: the paper reports 3.57% error on ImageNet test data.",
    ),
    note(
        "1810.04805",
        1,
        2018,
        ["Jacob Devlin", "Ming-Wei Chang", "Kenton Lee", "Kristina Toutanova"],
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "Abstract · Bidirectional pre-training for language understanding and extractive question answering.",
        "BERT scored 93.2 Test F1 on SQuAD v1.1.",
        "BERT scored 83.1 Test F1 on SQuAD v2.0.",
        "BERT scored 86.7 accuracy (%) on MultiNLI.",
        "BERT scored 80.5 score (%) on GLUE.",
    ),
    note(
        "1706.03762",
        1,
        2017,
        ["Ashish Vaswani et al."],
        "Attention Is All You Need",
        "Abstract · Encoder-decoder self-attention for machine translation.",
        "Transformer scored 28.4 BLEU on WMT 2014 English-to-German.",
        "Transformer scored 41.8 BLEU on WMT 2014 English-to-French.",
    ),
    note(
        "1905.11946",
        6,
        2019,
        ["Mingxing Tan", "Quoc V. Le"],
        "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks",
        "Table 2 · Compound scaling of CNNs for image classification. ResNet is a baseline reported in this comparison.",
        "EfficientNet-B7 scored 84.3 top-1 accuracy (%) on ImageNet.",
        "ResNet-50 scored 76.0 top-1 accuracy (%) on ImageNet.",
        "EfficientNet-B0 scored 77.1 top-1 accuracy (%) on ImageNet.",
        "ResNet-152 scored 77.8 top-1 accuracy (%) on ImageNet.",
    ),
    note(
        "2005.12872",
        9,
        2020,
        ["Nicolas Carion et al."],
        "End-to-End Object Detection with Transformers",
        "Table 1 · Set prediction for object detection. DETR and DETR-DC5 use a ResNet-50 backbone.",
        "DETR scored 42.0 AP on COCO validation.",
        "DETR-DC5 scored 43.3 AP on COCO validation.",
        "DETR-DC5-R101 scored 44.9 AP on COCO validation.",
    ),
    note(
        "2010.11929",
        6,
        2020,
        ["Alexey Dosovitskiy et al."],
        "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        "Table 2 · Vision Transformer with JFT pre-training. Mean image classification accuracy.",
        "ViT-H/14 scored 88.55 top-1 accuracy (%) on ImageNet.",
        "ViT-H/14 scored 90.72 top-1 accuracy (%) on ImageNet ReaL.",
        "ViT-H/14 scored 99.50 accuracy (%) on CIFAR-10.",
    ),
    note(
        "2005.11401",
        8,
        2020,
        ["Patrick Lewis et al."],
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "Table 6 · RAG ablations for open-domain question answering on development sets.",
        "RAG-Sequence scored 44.0 exact match on Natural Questions dev.",
        "RAG-Token scored 43.5 exact match on Natural Questions dev.",
        "RAG-Sequence scored 55.8 exact match on TriviaQA dev.",
        "RAG-Token scored 54.8 exact match on TriviaQA dev.",
    ),
    note(
        "2305.14314",
        10,
        2023,
        ["Tim Dettmers", "Artidoro Pagnoni", "Ari Holtzman", "Luke Zettlemoyer"],
        "QLoRA: Efficient Finetuning of Quantized LLMs",
        "Table 6 · Four-bit adapters. Scores relative to ChatGPT with wide confidence intervals.",
        "Guanaco 65B scored 99.3 relative score (%) on Vicuna zero-shot.",
        "Guanaco 33B scored 97.8 relative score (%) on Vicuna zero-shot.",
    ),
]
