#ifndef POINTNET2_OPS_H
#define POINTNET2_OPS_H

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>
#include <cstdio>

// ============================================================================
// Utility Functions
// ============================================================================

inline cudaError_t checkCuda(cudaError_t result, const char* message) {
    if (result != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s: %s\n", message, cudaGetErrorString(result));
        return result;
    }
    return result;
}

#define CHECK_CUDA(call) checkCuda((call), #call)

// ============================================================================
// Farthest Point Sampling (FPS)
// ============================================================================
// 功能：从输入点云中采样 npoint 个最远点
// 输入：xyz - [b, n, 3] 输入点云坐标
//       temp - [b, n] 临时缓冲区（存储最小距离）
// 输出：idx - [b, npoint] 采样点的索引

__global__ void farthest_point_sampling_kernel(
    int b, int n, int m,
    const float* __restrict__ dataset,
    float* __restrict__ temp,
    int* __restrict__ idxs
) {
    if (m <= 0) return;
    
    const int BlockSize = 512;
    __shared__ float dists[BlockSize];
    __shared__ int dists_i[BlockSize];
    const int BufferSize = 3072;
    __shared__ float buf[BufferSize * 3];
    
    for (int i = blockIdx.x; i < b; i += gridDim.x) {
        int old = 0;
        if (threadIdx.x == 0)
            idxs[i * m + 0] = old;
        
        // 初始化 temp 为最大值
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            temp[blockIdx.x * n + j] = 1e38f;
        }
        
        // 缓存部分点到共享内存
        for (int j = threadIdx.x; j < min(BufferSize, n) * 3; j += blockDim.x) {
            buf[j] = dataset[i * n * 3 + j];
        }
        __syncthreads();
        
        for (int j = 1; j < m; j++) {
            int besti = 0;
            float best = -1.0f;
            
            float x1 = dataset[i * n * 3 + old * 3 + 0];
            float y1 = dataset[i * n * 3 + old * 3 + 1];
            float z1 = dataset[i * n * 3 + old * 3 + 2];
            
            for (int k = threadIdx.x; k < n; k += blockDim.x) {
                float td = temp[blockIdx.x * n + k];
                float x2, y2, z2;
                
                if (k < BufferSize) {
                    x2 = buf[k * 3 + 0];
                    y2 = buf[k * 3 + 1];
                    z2 = buf[k * 3 + 2];
                } else {
                    x2 = dataset[i * n * 3 + k * 3 + 0];
                    y2 = dataset[i * n * 3 + k * 3 + 1];
                    z2 = dataset[i * n * 3 + k * 3 + 2];
                }
                
                float d = (x2 - x1) * (x2 - x1) + 
                          (y2 - y1) * (y2 - y1) + 
                          (z2 - z1) * (z2 - z1);
                
                float d2 = fminf(d, td);
                if (d2 != td)
                    temp[blockIdx.x * n + k] = d2;
                
                if (d2 > best) {
                    best = d2;
                    besti = k;
                }
            }
            
            dists[threadIdx.x] = best;
            dists_i[threadIdx.x] = besti;
            
            // 归约找到最大距离的点
            for (int u = 0; (1 << u) < blockDim.x; u++) {
                __syncthreads();
                if (threadIdx.x < (blockDim.x >> (u + 1))) {
                    int i1 = (threadIdx.x * 2) << u;
                    int i2 = (threadIdx.x * 2 + 1) << u;
                    if (dists[i1] < dists[i2]) {
                        dists[i1] = dists[i2];
                        dists_i[i1] = dists_i[i2];
                    }
                }
            }
            __syncthreads();
            
            old = dists_i[0];
            if (threadIdx.x == 0)
                idxs[i * m + j] = old;
        }
    }
}

inline void farthest_point_sampling_launcher(
    int b, int n, int m,
    const float* xyz,
    float* temp,
    int* idx
) {
    farthest_point_sampling_kernel<<<32, 512>>>(b, n, m, xyz, temp, idx);
    CHECK_CUDA(cudaGetLastError());
}

// ============================================================================
// Query Ball Point (球查询)
// ============================================================================
// 功能：对于 xyz2 中的每个点，在 xyz1 中找到半径内的所有邻居
// 输入：xyz1 - [b, n, 3] 参考点云
//       xyz2 - [b, m, 3] 查询点云
//       radius - 搜索半径
//       nsample - 最大邻居数
// 输出：idx - [b, m, nsample] 邻居索引
//       pts_cnt - [b, m] 实际邻居数量

__global__ void query_ball_point_kernel(
    int b, int n, int m,
    float radius, int nsample,
    const float* __restrict__ xyz1,
    const float* __restrict__ xyz2,
    int* __restrict__ idx,
    int* __restrict__ pts_cnt
) {
    int batch_index = blockIdx.x;
    xyz1 += n * 3 * batch_index;
    xyz2 += m * 3 * batch_index;
    idx += m * nsample * batch_index;
    pts_cnt += m * batch_index;
    
    int index = threadIdx.x;
    int stride = blockDim.x;
    
    for (int j = index; j < m; j += stride) {
        int cnt = 0;
        float x2 = xyz2[j * 3 + 0];
        float y2 = xyz2[j * 3 + 1];
        float z2 = xyz2[j * 3 + 2];
        
        for (int k = 0; k < n; ++k) {
            if (cnt == nsample) break;
            
            float x1 = xyz1[k * 3 + 0];
            float y1 = xyz1[k * 3 + 1];
            float z1 = xyz1[k * 3 + 2];
            
            float d = fmaxf(sqrtf((x2-x1)*(x2-x1) + (y2-y1)*(y2-y1) + (z2-z1)*(z2-z1)), 1e-20f);
            
            if (d < radius) {
                if (cnt == 0) {
                    // 如果点数不足 nsample，用第一个点填充
                    for (int l = 0; l < nsample; ++l)
                        idx[j * nsample + l] = k;
                }
                idx[j * nsample + cnt] = k;
                cnt++;
            }
        }
        pts_cnt[j] = cnt;
    }
}

inline void query_ball_point_launcher(
    int b, int n, int m,
    float radius, int nsample,
    const float* xyz1,
    const float* xyz2,
    int* idx,
    int* pts_cnt
) {
    query_ball_point_kernel<<<b, 256>>>(b, n, m, radius, nsample, xyz1, xyz2, idx, pts_cnt);
    CHECK_CUDA(cudaGetLastError());
}

// ============================================================================
// Group Point (点特征分组)
// ============================================================================
// 功能：根据索引收集点特征
// 输入：points - [b, n, c] 点特征
//       idx - [b, m, nsample] 分组索引
// 输出：out - [b, m, nsample, c] 分组后的特征

__global__ void group_point_kernel(
    int b, int n, int c, int m, int nsample,
    const float* __restrict__ points,
    const int* __restrict__ idx,
    float* __restrict__ out
) {
    int batch_index = blockIdx.x;
    points += n * c * batch_index;
    idx += m * nsample * batch_index;
    out += m * nsample * c * batch_index;
    
    int index = threadIdx.x;
    int stride = blockDim.x;
    
    for (int j = index; j < m; j += stride) {
        for (int k = 0; k < nsample; ++k) {
            int ii = idx[j * nsample + k];
            for (int l = 0; l < c; ++l) {
                out[j * nsample * c + k * c + l] = points[ii * c + l];
            }
        }
    }
}

inline void group_point_launcher(
    int b, int n, int c, int m, int nsample,
    const float* points,
    const int* idx,
    float* out
) {
    group_point_kernel<<<b, 256>>>(b, n, c, m, nsample, points, idx, out);
    CHECK_CUDA(cudaGetLastError());
}

// ============================================================================
// Group Point Gradient (点特征分组梯度)
// ============================================================================
// 功能：计算分组操作的梯度（反向传播）
// 输入：grad_out - [b, m, nsample, c] 输出梯度
//       idx - [b, m, nsample] 分组索引
// 输出：grad_points - [b, n, c] 输入点梯度

__global__ void group_point_grad_kernel(
    int b, int n, int c, int m, int nsample,
    const float* __restrict__ grad_out,
    const int* __restrict__ idx,
    float* __restrict__ grad_points
) {
    int batch_index = blockIdx.x;
    idx += m * nsample * batch_index;
    grad_out += m * nsample * c * batch_index;
    grad_points += n * c * batch_index;
    
    int index = threadIdx.x;
    int stride = blockDim.x;
    
    for (int j = index; j < m; j += stride) {
        for (int k = 0; k < nsample; ++k) {
            int ii = idx[j * nsample + k];
            for (int l = 0; l < c; ++l) {
                atomicAdd(&grad_points[ii * c + l], grad_out[j * nsample * c + k * c + l]);
            }
        }
    }
}

inline void group_point_grad_launcher(
    int b, int n, int c, int m, int nsample,
    const float* grad_out,
    const int* idx,
    float* grad_points
) {
    group_point_grad_kernel<<<b, 256>>>(b, n, c, m, nsample, grad_out, idx, grad_points);
    CHECK_CUDA(cudaGetLastError());
}

// ============================================================================
// Three Nearest Neighbors (三最近邻搜索)
// ============================================================================
// 功能：为 xyz1 中的每个点在 xyz2 中找到 3 个最近邻
// 输入：xyz1 - [b, n, 3] 查询点云
//       xyz2 - [b, m, 3] 参考点云
// 输出：dist - [b, n, 3] 到三个最近邻的距离（平方）
//       idx - [b, n, 3] 三个最近邻的索引

__global__ void three_nn_kernel(
    int b, int n, int m,
    const float* __restrict__ xyz1,
    const float* __restrict__ xyz2,
    float* __restrict__ dist,
    int* __restrict__ idx
) {
    int batch_index = blockIdx.x;
    xyz1 += n * 3 * batch_index;
    xyz2 += m * 3 * batch_index;
    dist += n * 3 * batch_index;
    idx += n * 3 * batch_index;
    
    int index = threadIdx.x;
    int stride = blockDim.x;
    
    for (int j = index; j < n; j += stride) {
        float x1 = xyz1[j * 3 + 0];
        float y1 = xyz1[j * 3 + 1];
        float z1 = xyz1[j * 3 + 2];
        
        double best1 = 1e40, best2 = 1e40, best3 = 1e40;
        int besti1 = 0, besti2 = 0, besti3 = 0;
        
        for (int k = 0; k < m; ++k) {
            float x2 = xyz2[k * 3 + 0];
            float y2 = xyz2[k * 3 + 1];
            float z2 = xyz2[k * 3 + 2];
            
            double d = (double)(x2 - x1) * (x2 - x1) + 
                       (double)(y2 - y1) * (y2 - y1) + 
                       (double)(z2 - z1) * (z2 - z1);
            
            if (d < best1) {
                best3 = best2; besti3 = besti2;
                best2 = best1; besti2 = besti1;
                best1 = d; besti1 = k;
            } else if (d < best2) {
                best3 = best2; besti3 = besti2;
                best2 = d; besti2 = k;
            } else if (d < best3) {
                best3 = d; besti3 = k;
            }
        }
        
        dist[j * 3 + 0] = (float)best1;
        idx[j * 3 + 0] = besti1;
        dist[j * 3 + 1] = (float)best2;
        idx[j * 3 + 1] = besti2;
        dist[j * 3 + 2] = (float)best3;
        idx[j * 3 + 2] = besti3;
    }
}

inline void three_nn_launcher(
    int b, int n, int m,
    const float* xyz1,
    const float* xyz2,
    float* dist,
    int* idx
) {
    three_nn_kernel<<<b, 256>>>(b, n, m, xyz1, xyz2, dist, idx);
    CHECK_CUDA(cudaGetLastError());
}

// ============================================================================
// Three Interpolate (三最近邻插值)
// ============================================================================
// 功能：基于三最近邻进行特征插值
// 输入：points - [b, m, c] 参考点特征
//       idx - [b, n, 3] 三最近邻索引
//       weight - [b, n, 3] 插值权重（通常为距离的倒数归一化）
// 输出：out - [b, n, c] 插值后的特征

__global__ void three_interpolate_kernel(
    int b, int m, int c, int n,
    const float* __restrict__ points,
    const int* __restrict__ idx,
    const float* __restrict__ weight,
    float* __restrict__ out
) {
    int batch_index = blockIdx.x;
    points += m * c * batch_index;
    idx += n * 3 * batch_index;
    weight += n * 3 * batch_index;
    out += n * c * batch_index;
    
    int index = threadIdx.x;
    int stride = blockDim.x;
    
    for (int j = index; j < n; j += stride) {
        float w1 = weight[j * 3 + 0];
        float w2 = weight[j * 3 + 1];
        float w3 = weight[j * 3 + 2];
        
        int i1 = idx[j * 3 + 0];
        int i2 = idx[j * 3 + 1];
        int i3 = idx[j * 3 + 2];
        
        for (int l = 0; l < c; ++l) {
            out[j * c + l] = points[i1 * c + l] * w1 + 
                            points[i2 * c + l] * w2 + 
                            points[i3 * c + l] * w3;
        }
    }
}

inline void three_interpolate_launcher(
    int b, int m, int c, int n,
    const float* points,
    const int* idx,
    const float* weight,
    float* out
) {
    three_interpolate_kernel<<<b, 256>>>(b, m, c, n, points, idx, weight, out);
    CHECK_CUDA(cudaGetLastError());
}

// ============================================================================
// Three Interpolate Gradient (三最近邻插值梯度)
// ============================================================================
// 功能：计算插值操作的梯度（反向传播）
// 输入：grad_out - [b, n, c] 输出梯度
//       idx - [b, n, 3] 三最近邻索引
//       weight - [b, n, 3] 插值权重
// 输出：grad_points - [b, m, c] 参考点梯度

__global__ void three_interpolate_grad_kernel(
    int b, int n, int c, int m,
    const float* __restrict__ grad_out,
    const int* __restrict__ idx,
    const float* __restrict__ weight,
    float* __restrict__ grad_points
) {
    int batch_index = blockIdx.x;
    grad_out += n * c * batch_index;
    idx += n * 3 * batch_index;
    weight += n * 3 * batch_index;
    grad_points += m * c * batch_index;
    
    int index = threadIdx.x;
    int stride = blockDim.x;
    
    for (int j = index; j < n; j += stride) {
        float w1 = weight[j * 3 + 0];
        float w2 = weight[j * 3 + 1];
        float w3 = weight[j * 3 + 2];
        
        int i1 = idx[j * 3 + 0];
        int i2 = idx[j * 3 + 1];
        int i3 = idx[j * 3 + 2];
        
        for (int l = 0; l < c; ++l) {
            atomicAdd(&grad_points[i1 * c + l], grad_out[j * c + l] * w1);
            atomicAdd(&grad_points[i2 * c + l], grad_out[j * c + l] * w2);
            atomicAdd(&grad_points[i3 * c + l], grad_out[j * c + l] * w3);
        }
    }
}

inline void three_interpolate_grad_launcher(
    int b, int n, int c, int m,
    const float* grad_out,
    const int* idx,
    const float* weight,
    float* grad_points
) {
    three_interpolate_grad_kernel<<<b, 256>>>(b, n, c, m, grad_out, idx, weight, grad_points);
    CHECK_CUDA(cudaGetLastError());
}

#endif // POINTNET2_OPS_H
