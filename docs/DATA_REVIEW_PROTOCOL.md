# V1 数据质量复核与修订协议

本协议把模型辅助筛查转化为可审查、可复现的数据工作。候选脚本只读原始数据，不会自动写入或删除标签。

## 1. 复核顺序

1. 运行 \`scripts/audit_dataset.py\`，保存原始结构审计报告。
2. 使用基线 \`weights/best.pt\` 运行 \`scripts/mine_review_candidates.py\`，先审查 train，再对 val 做只读诊断。
3. 按候选类型、类别、置信度和原图预览人工检查。优先关注 Table、Chair、Bus、Cat、拥挤图、超大框、贴边框和疑似类别混淆。
4. 每个候选必须回到原图确认。未匹配预测可能是误检，也可能是漏标；模型未检出 GT 也不代表标签错误。
5. 只对确认的问题创建独立、版本化的训练集修订。保留原始文件、修订版、修改人、日期、原因和逐行差异；不要覆盖 starter kit 原始数据。
6. 在相同模型结构、官方初始权重、640 输入尺寸和可对照的训练配置下复训，并在原始、固定 val 标签上比较。

## 2. train / val / test 边界

- \`train\`：可提出待人工确认的修订；只允许修订确认的问题，并保存修订前后差异。
- \`val\`：只用于错误分析和评估；禁止加入训练，禁止为提高指标而修改 val 标签。
- \`test\`：无公开标签；不得用测试集结果选择阈值或调参。

## 3. 每条修订记录至少包含

| 字段 | 说明 |
|---|---|
| image_id | 原图 ID |
| split | train / val（实际修订只允许 train） |
| object_index | 原标签行或新增对象序号 |
| change_type | add_missing / class_fix / box_fix / remove_confirmed_false_label |
| before / after | 修订前后类别及归一化 xywh |
| evidence | 原图中支持修订的可见证据 |
| reviewer | 实际复核人 |
| reviewed_at | 实际复核日期 |
| dataset_revision | 修订版本或 3LC 数据表版本 |

## 4. 前后对照

至少报告官方主指标 mAP@0.5、每类 AP50、Precision、Recall、训练参数、初始权重 SHA256、最终权重 SHA256、数据修订版本和验证标签版本。不要只报告总体指标；弱类或关键类别明显下降时必须如实解释。

置信度阈值脚本只提供固定 IoU=0.5 下的 Precision / Recall / F1 operating point，不是 AP50。配对 Bootstrap 使用本地 COCO-style AP50 实现，仅用于比较稳定性，不是 3LC 官方 evaluator。
