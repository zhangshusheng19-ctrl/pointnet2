#ifndef POINTNET2_UTILS_H
#define POINTNET2_UTILS_H

#include <cuda_runtime.h>
#include <cmath>

// ============================================================================
// 权重计算工具函数（用于三最近邻插值）
// ============================================================================

/**
 * 计算三最近邻插值的权重
 * 权重基于距离的倒数：w_i = (1/d_i) / sum(1/d_j)
 * 
 * @param dist 距离数组 [b, n, 3]（平方距离）
 * @param weight 输出权重数组 [b, n, 3]
 * @param b batch size
 * @param n 点数
 */
inline void compute_interpolation_weights_cpu(
    const float* dist,
    float* weight,
    int b, int n
) {
    for (int i = 0; i < b * n * 3; ++i) {
        weight[i] = 0.0f;
    }
    
    for (int i = 0; i < b; ++i) {
        for (int j = 0; j < n; ++j) {
            float d1 = dist[j * 3 + 0];
            float d2 = dist[j * 3 + 1];
            float d3 = dist[j * 3 + 2];
            
            // 处理距离为 0 的情况
            if (d1 < 1e-10f && d2 < 1e-10f && d3 < 1e-10f) {
                weight[j * 3 + 0] = 1.0f / 3.0f;
                weight[j * 3 + 1] = 1.0f / 3.0f;
                weight[j * 3 + 2] = 1.0f / 3.0f;
            } else {
                float w1 = (d1 < 1e-10f) ? 1e10f : 1.0f / d1;
                float w2 = (d2 < 1e-10f) ? 1e10f : 1.0f / d2;
                float w3 = (d3 < 1e-10f) ? 1e10f : 1.0f / d3;
                
                float wsum = w1 + w2 + w3;
                weight[j * 3 + 0] = w1 / wsum;
                weight[j * 3 + 1] = w2 / wsum;
                weight[j * 3 + 2] = w3 / wsum;
            }
        }
        dist += n * 3;
        weight += n * 3;
    }
}

// ============================================================================
// 内存管理辅助函数
// ============================================================================

/**
 * 分配 CUDA 设备内存并检查错误
 */
template<typename T>
inline cudaError_t cuda_malloc(T** ptr, size_t count, const char* name = "unknown") {
    cudaError_t err = cudaMalloc((void**)ptr, count * sizeof(T));
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate %zu bytes for '%s'\n", count * sizeof(T), name);
    }
    return err;
}

/**
 * 复制数据到 GPU
 */
template<typename T>
inline cudaError_t cuda_memcpy_to_device(T* dst, const T* src, size_t count) {
    return cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice);
}

/**
 * 从 GPU 复制数据
 */
template<typename T>
inline cudaError_t cuda_memcpy_from_device(T* dst, const T* src, size_t count) {
    return cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost);
}

/**
 * 设置 GPU 内存为特定值
 */
template<typename T>
inline cudaError_t cuda_memset_device(T* ptr, int value, size_t count) {
    return cudaMemset(ptr, value, count * sizeof(T));
}

// ============================================================================
// 简化的一体化 API（可选）
// ============================================================================

/**
 * PointNet2 采样和分组操作封装类
 * 提供简单易用的接口进行点云下采样和特征分组
 */
class PointNet2Sampler {
public:
    PointNet2Sampler() : temp_buffer_(nullptr), idx_buffer_(nullptr) {}
    
    ~PointNet2Sampler() {
        if (temp_buffer_) cudaFree(temp_buffer_);
        if (idx_buffer_) cudaFree(idx_buffer_);
    }
    
    /**
     * 执行最远点采样
     * @param xyz 输入点云 [b, n, 3]
     * @param b batch size
     * @param n 输入点数
     * @param m 输出点数
     * @return 采样索引 [b, m]
     */
    int* sample_farthest_points(const float* xyz, int b, int n, int m) {
        // 分配临时缓冲区
        if (temp_buffer_) cudaFree(temp_buffer_);
        if (idx_buffer_) cudaFree(idx_buffer_);
        
        cuda_malloc(&temp_buffer_, b * n, "temp_buffer");
        cuda_malloc(&idx_buffer_, b * m, "idx_buffer");
        
        // 调用 FPS kernel
        farthest_point_sampling_launcher(b, n, m, xyz, temp_buffer_, idx_buffer_);
        cudaDeviceSynchronize();
        
        return idx_buffer_;
    }
    
    /**
     * 执行球查询和特征分组
     * @param xyz1 参考点云 [b, n, 3]
     * @param xyz2 查询点云 [b, m, 3]
     * @param points 点特征 [b, n, c]
     * @param radius 搜索半径
     * @param nsample 最大邻居数
     * @param b, n, m, c 维度参数
     * @param grouped_points 输出分组特征 [b, m, nsample, c]
     */
    void group_points(
        const float* xyz1, const float* xyz2,
        const float* points,
        float radius, int nsample,
        int b, int n, int m, int c,
        float* grouped_points
    ) {
        int* idx = nullptr;
        int* pts_cnt = nullptr;
        
        cuda_malloc(&idx, b * m * nsample, "group_idx");
        cuda_malloc(&pts_cnt, b * m, "pts_cnt");
        
        // 球查询
        query_ball_point_launcher(b, n, m, radius, nsample, xyz1, xyz2, idx, pts_cnt);
        
        // 特征分组
        group_point_launcher(b, n, c, m, nsample, points, idx, grouped_points);
        
        cudaDeviceSynchronize();
        
        cudaFree(idx);
        cudaFree(pts_cnt);
    }
    
private:
    float* temp_buffer_;
    int* idx_buffer_;
};

#endif // POINTNET2_UTILS_H
