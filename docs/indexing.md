# ATen 整数与选择算子

长序列解码时，常量步长位置不需要主机张量或前缀依赖。`gaudi_arange_start_out` 用 ATen RangeUtils 计算长度，直接生成 int32 或 int64 输出。原有的窄转换要按四字节步长截取，宽转换还要生成符号张量。现在两者都通过 `cast_index_width` 调用一个 GaudiRT 设备算子。转换保留符号扩展和低位截取语义。

`row_topk` 的临时存储归运行时管理。ATen 负责传递当前设备的 SRAM arena，记录本次峰值，并将输出列号转为 PyTorch 的 int64。不同版本的 C++ 签名不可混用，须同步构建 GaudiRT 244225b 或包含这些变更的版本。实测环境为 PyTorch 2.11.0a0+git009b5f6。

Gaudi2 上 128K 窄转换从约 109 µs 降到 5.87 µs。单卡运行 [索引回归](../tests/test_indexing_graph.py) 时将 FLASHINFER_GAUDI_MODULE_ID 指向空闲设备。21 项通过，包含跨 32 位范围的正负步长、尾向量、并列值、页表步长和跨批工作区复用。仓外 idx4.log 的 SHA256 为 `1b396571abe2d37f640fc5bee228c7429f631d1d3caaa71f4ba89b9e0af83079`。
