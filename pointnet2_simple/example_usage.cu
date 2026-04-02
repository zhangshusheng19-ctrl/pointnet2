/**
 * PointNet2 关键 CUDA 操作示例代码
 * 
 * 本文件演示如何使用 pointnet2_ops.h 中的核心函数进行点云处理
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "pointnet2_ops.h"
#include "pointnet2_utils.h"

// 简单的 CUDA 错误检查宏
#define CUDA_CHECK(err) \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    }

int main() {
    // ==================== 参数设置 ====================
    const int batch_size = 2;      // batch 大小
    const int n_points = 1024;     // 输入点数
    const int m_samples = 256;     // 采样点数
    const int n_channels = 64;     // 特征通道数
    const int nsample = 32;        // 球查询最大邻居数
    const float radius = 0.5f;     // 球查询半径
    
    printf("PointNet2 CUDA Operations Demo\n");
    printf("==============================\n");
    printf("Batch size: %d\n", batch_size);
    printf("Input points: %d\n", n_points);
    printf("Sampled points: %d\n", m_samples);
    printf("Feature channels: %d\n", n_channels);
    printf("Ball query radius: %.2f, nsample: %d\n\n", radius, nsample);
    
    // ==================== 主机内存分配 ====================
    size_t xyz_size = batch_size * n_points * 3;
    size_t feat_size = batch_size * n_points * n_channels;
    
    float* h_xyz = new float[xyz_size];
    float* h_features = new float[feat_size];
    int* h_fps_idx = new int[batch_size * m_samples];
    float* h_sampled_xyz = new float[batch_size * m_samples * 3];
    float* h_grouped_feat = new float[batch_size * m_samples * nsample * n_channels];
    
    // 初始化随机点云数据
    for (size_t i = 0; i < xyz_size; ++i) {
        h_xyz[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;  // [-1, 1]
    }
    for (size_t i = 0; i < feat_size; ++i) {
        h_features[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    
    // ==================== 设备内存分配 ====================
    float *d_xyz, *d_features, *d_temp, *d_sampled_xyz;
    int *d_fps_idx, *d_query_idx;
    float *d_grouped_feat;
    
    CUDA_CHECK(cudaMalloc(&d_xyz, xyz_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_features, feat_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp, batch_size * n_points * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fps_idx, batch_size * m_samples * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_query_idx, batch_size * m_samples * nsample * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_grouped_feat, batch_size * m_samples * nsample * n_channels * sizeof(float)));
    
    // 复制数据到 GPU
    CUDA_CHECK(cudaMemcpy(d_xyz, h_xyz, xyz_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_features, h_features, feat_size * sizeof(float), cudaMemcpyHostToDevice));
    
    // ==================== 1. 最远点采样 (FPS) ====================
    printf("1. Running Farthest Point Sampling...\n");
    farthest_point_sampling_launcher(batch_size, n_points, m_samples, d_xyz, d_temp, d_fps_idx);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // 复制采样索引回 CPU
    CUDA_CHECK(cudaMemcpy(h_fps_idx, d_fps_idx, batch_size * m_samples * sizeof(int), cudaMemcpyDeviceToHost));
    printf("   FPS completed. First 10 indices (batch 0): ");
    for (int i = 0; i < 10; ++i) {
        printf("%d ", h_fps_idx[i]);
    }
    printf("\n\n");
    
    // ==================== 2. Gather Points (收集采样点坐标) ====================
    printf("2. Gathering sampled point coordinates...\n");
    CUDA_CHECK(cudaMalloc(&d_sampled_xyz, batch_size * m_samples * 3 * sizeof(float)));
    
    // 使用 group_point 来收集 XYZ 坐标（将坐标视为 3 通道特征）
    group_point_launcher(batch_size, n_points, 3, m_samples, 1, d_xyz, d_fps_idx, d_sampled_xyz);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_sampled_xyz, d_sampled_xyz, batch_size * m_samples * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    printf("   Sampled XYZ (first point, batch 0): (%.4f, %.4f, %.4f)\n\n", 
           h_sampled_xyz[0], h_sampled_xyz[1], h_sampled_xyz[2]);
    
    // ==================== 3. Query Ball Point (球查询) ====================
    printf("3. Running Ball Query...\n");
    int* h_pts_cnt = new int[batch_size * m_samples];
    int* d_pts_cnt;
    CUDA_CHECK(cudaMalloc(&d_pts_cnt, batch_size * m_samples * sizeof(int)));
    
    query_ball_point_launcher(batch_size, n_points, m_samples, radius, nsample, 
                              d_xyz, d_sampled_xyz, d_query_idx, d_pts_cnt);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_pts_cnt, d_pts_cnt, batch_size * m_samples * sizeof(int), cudaMemcpyDeviceToHost));
    printf("   Ball query completed. Average neighbors: %.2f\n\n",
           static_cast<float>(h_pts_cnt[0] + h_pts_cnt[1]) / (2 * m_samples) * m_samples);
    
    // ==================== 4. Group Points (特征分组) ====================
    printf("4. Grouping point features...\n");
    group_point_launcher(batch_size, n_points, n_channels, m_samples, nsample, 
                         d_features, d_query_idx, d_grouped_feat);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_grouped_feat, d_grouped_feat, 
                          batch_size * m_samples * nsample * n_channels * sizeof(float), 
                          cudaMemcpyDeviceToHost));
    printf("   Feature grouping completed. Output shape: [%d, %d, %d, %d]\n\n",
           batch_size, m_samples, nsample, n_channels);
    
    // ==================== 5. Three Nearest Neighbors (三最近邻搜索) ====================
    printf("5. Running Three Nearest Neighbors search...\n");
    int n_upsample = 512;  // 上采样点数
    float* h_xyz_up = new float[batch_size * n_upsample * 3];
    int* h_3nn_idx = new int[batch_size * n_upsample * 3];
    float* h_3nn_dist = new float[batch_size * n_upsample * 3];
    
    float *d_xyz_up, *d_3nn_dist;
    int *d_3nn_idx;
    
    // 生成上采样点（简单起见，使用随机点）
    for (size_t i = 0; i < batch_size * n_upsample * 3; ++i) {
        h_xyz_up[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    }
    
    CUDA_CHECK(cudaMalloc(&d_xyz_up, batch_size * n_upsample * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_3nn_idx, batch_size * n_upsample * 3 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_3nn_dist, batch_size * n_upsample * 3 * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_xyz_up, h_xyz_up, batch_size * n_upsample * 3 * sizeof(float), cudaMemcpyHostToDevice));
    
    three_nn_launcher(batch_size, n_upsample, m_samples, d_xyz_up, d_sampled_xyz, d_3nn_dist, d_3nn_idx);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_3nn_idx, d_3nn_idx, batch_size * n_upsample * 3 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_3nn_dist, d_3nn_dist, batch_size * n_upsample * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    
    printf("   3NN completed. First neighbor indices: %d, %d, %d\n",
           h_3nn_idx[0], h_3nn_idx[1], h_3nn_idx[2]);
    printf("   Corresponding squared distances: %.6f, %.6f, %.6f\n\n",
           h_3nn_dist[0], h_3nn_dist[1], h_3nn_dist[2]);
    
    // ==================== 6. Compute Interpolation Weights ====================
    printf("6. Computing interpolation weights...\n");
    float* h_weights = new float[batch_size * n_upsample * 3];
    compute_interpolation_weights_cpu(h_3nn_dist, h_weights, batch_size, n_upsample);
    printf("   Weights computed. First set: %.4f, %.4f, %.4f (sum: %.4f)\n\n",
           h_weights[0], h_weights[1], h_weights[2], 
           h_weights[0] + h_weights[1] + h_weights[2]);
    
    // ==================== 7. Three Interpolate (特征插值) ====================
    printf("7. Running Three Interpolate...\n");
    // 首先为采样点创建一些特征
    float* h_sampled_feat = new float[batch_size * m_samples * n_channels];
    for (size_t i = 0; i < batch_size * m_samples * n_channels; ++i) {
        h_sampled_feat[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    
    float *d_sampled_feat, *d_interpolated_feat;
    CUDA_CHECK(cudaMalloc(&d_sampled_feat, batch_size * m_samples * n_channels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_interpolated_feat, batch_size * n_upsample * n_channels * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_sampled_feat, h_sampled_feat, 
                          batch_size * m_samples * n_channels * sizeof(float), 
                          cudaMemcpyHostToDevice));
    
    float* d_weights;
    CUDA_CHECK(cudaMalloc(&d_weights, batch_size * n_upsample * 3 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_weights, h_weights, batch_size * n_upsample * 3 * sizeof(float), cudaMemcpyHostToDevice));
    
    three_interpolate_launcher(batch_size, m_samples, n_channels, n_upsample,
                               d_sampled_feat, d_3nn_idx, d_weights, d_interpolated_feat);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    float* h_interpolated_feat = new float[batch_size * n_upsample * n_channels];
    CUDA_CHECK(cudaMemcpy(h_interpolated_feat, d_interpolated_feat,
                          batch_size * n_upsample * n_channels * sizeof(float),
                          cudaMemcpyDeviceToHost));
    
    printf("   Interpolation completed. Output shape: [%d, %d, %d]\n",
           batch_size, n_upsample, n_channels);
    printf("   First feature vector (first 5 channels): ");
    for (int i = 0; i < 5; ++i) {
        printf("%.4f ", h_interpolated_feat[i]);
    }
    printf("\n\n");
    
    // ==================== 清理内存 ====================
    printf("Cleaning up...\n");
    
    // Host memory
    delete[] h_xyz;
    delete[] h_features;
    delete[] h_fps_idx;
    delete[] h_sampled_xyz;
    delete[] h_grouped_feat;
    delete[] h_pts_cnt;
    delete[] h_xyz_up;
    delete[] h_3nn_idx;
    delete[] h_3nn_dist;
    delete[] h_weights;
    delete[] h_sampled_feat;
    delete[] h_interpolated_feat;
    
    // Device memory
    cudaFree(d_xyz);
    cudaFree(d_features);
    cudaFree(d_temp);
    cudaFree(d_fps_idx);
    cudaFree(d_query_idx);
    cudaFree(d_grouped_feat);
    cudaFree(d_pts_cnt);
    cudaFree(d_sampled_xyz);
    cudaFree(d_xyz_up);
    cudaFree(d_3nn_idx);
    cudaFree(d_3nn_dist);
    cudaFree(d_weights);
    cudaFree(d_sampled_feat);
    cudaFree(d_interpolated_feat);
    
    printf("Done!\n");
    return 0;
}
