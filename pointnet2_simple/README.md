# PointNet2 简化版 CUDA/C++ 代码

本目录包含从原始 PointNet2 TensorFlow 实现中提取并简化的核心 CUDA/C++ 代码，专注于 XYZ 坐标点云编码操作。

## 文件结构

```
pointnet2_simple/
├── pointnet2_ops.h       # 核心 CUDA kernel 和启动函数（单头文件）
├── pointnet2_utils.h     # 工具函数和高级封装类
├── example_usage.cu      # 完整使用示例
└── README.md             # 本说明文档
```

## 核心功能

### 1. 最远点采样 (Farthest Point Sampling, FPS)
从输入点云中迭代采样指定数量的点，使得采样点之间的最小距离最大化。

**函数签名:**
```cpp
void farthest_point_sampling_launcher(
    int b,      // batch size
    int n,      // 输入点数
    int m,      // 输出采样点数
    const float* xyz,    // [b, n, 3] 输入点云
    float* temp,         // [b, n] 临时缓冲区
    int* idx             // [b, m] 输出采样索引
)
```

### 2. 球查询 (Query Ball Point)
对于每个查询点，在给定半径内找到所有邻居点。

**函数签名:**
```cpp
void query_ball_point_launcher(
    int b,          // batch size
    int n,          // 参考点云点数
    int m,          // 查询点云点数
    float radius,   // 搜索半径
    int nsample,    // 最大邻居数
    const float* xyz1,    // [b, n, 3] 参考点云
    const float* xyz2,    // [b, m, 3] 查询点云
    int* idx,             // [b, m, nsample] 邻居索引
    int* pts_cnt          // [b, m] 实际邻居数量
)
```

### 3. 点特征分组 (Group Point)
根据索引收集点特征，用于将局部邻域的特征组织在一起。

**函数签名:**
```cpp
void group_point_launcher(
    int b,          // batch size
    int n,          // 点数
    int c,          // 特征通道数
    int m,          // 查询点数
    int nsample,    // 每个点的邻居数
    const float* points,    // [b, n, c] 点特征
    const int* idx,         // [b, m, nsample] 分组索引
    float* out              // [b, m, nsample, c] 分组后特征
)
```

### 4. 三最近邻搜索 (Three Nearest Neighbors)
为每个查询点找到三个最近的邻居点，用于插值操作。

**函数签名:**
```cpp
void three_nn_launcher(
    int b,          // batch size
    int n,          // 查询点数
    int m,          // 参考点数
    const float* xyz1,    // [b, n, 3] 查询点云
    const float* xyz2,    // [b, m, 3] 参考点云
    float* dist,          // [b, n, 3] 到三个最近邻的距离（平方）
    int* idx              // [b, n, 3] 三个最近邻的索引
)
```

### 5. 三最近邻插值 (Three Interpolate)
基于三个最近邻进行特征插值，常用于点云上采样。

**函数签名:**
```cpp
void three_interpolate_launcher(
    int b,              // batch size
    int m,              // 参考点数
    int c,              // 特征通道数
    int n,              // 查询点数
    const float* points,    // [b, m, c] 参考点特征
    const int* idx,         // [b, n, 3] 三最近邻索引
    const float* weight,    // [b, n, 3] 插值权重
    float* out              // [b, n, c] 插值后特征
)
```

## 编译示例

```bash
# 编译示例程序
nvcc -o demo example_usage.cu -std=c++11

# 运行
./demo
```

## 使用示例

### 基本用法

```cpp
#include "pointnet2_ops.h"

// 假设已有 GPU 数据
float* d_xyz;      // [batch, 1024, 3]
float* d_features; // [batch, 1024, 64]
int batch_size = 8;
int n_points = 1024;
int n_samples = 256;

// 1. 分配临时内存
float* d_temp;
int* d_idx;
cudaMalloc(&d_temp, batch_size * n_points * sizeof(float));
cudaMalloc(&d_idx, batch_size * n_samples * sizeof(int));

// 2. 执行最远点采样
farthest_point_sampling_launcher(batch_size, n_points, n_samples, 
                                  d_xyz, d_temp, d_idx);

// 3. 使用采样索引收集点
float* d_sampled_xyz;
cudaMalloc(&d_sampled_xyz, batch_size * n_samples * 3 * sizeof(float));
group_point_launcher(batch_size, n_points, 3, n_samples, 1, 
                     d_xyz, d_idx, d_sampled_xyz);
```

### 使用高级封装类

```cpp
#include "pointnet2_utils.h"

PointNet2Sampler sampler;

// 最远点采样
int* fps_idx = sampler.sample_farthest_points(d_xyz, batch_size, n_points, n_samples);

// 球查询 + 特征分组
sampler.group_points(d_xyz, d_sampled_xyz, d_features, 
                     0.5f, 32, batch_size, n_points, n_samples, 64, 
                     d_grouped_features);
```

## 数据布局说明

所有数组均采用 **行优先 (row-major)** 布局：

- `xyz[b, n, 3]`: `xyz[(b*n*3) + (n*3) + 0]` 对应第 b 个 batch、第 n 个点的 X 坐标
- `features[b, n, c]`: `features[(b*n*c) + (n*c) + channel]`

## 梯度计算

反向传播操作也包含在头文件中：

- `group_point_grad_launcher` - 特征分组的梯度
- `three_interpolate_grad_launcher` - 插值的梯度

使用方式与正向操作类似，只需传入梯度张量即可。

## 注意事项

1. **内存对齐**: 确保 GPU 内存正确分配和对齐
2. **错误检查**: 建议在生产代码中添加 CUDA 错误检查
3. **同步**: kernel 启动后需要调用 `cudaDeviceSynchronize()` 或使用流依赖
4. **数值稳定性**: 距离计算中已添加小值避免除零

## 参考文献

- Qi, C.R., et al. "PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space." NeurIPS 2017.
- 原始实现：https://github.com/charlesq34/pointnet2
