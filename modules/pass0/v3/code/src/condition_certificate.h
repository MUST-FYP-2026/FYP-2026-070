#pragma once
#include <cmath>
#include <algorithm>

// Sufficient condition ONLY. For SPD H=LL^T:
// lambda_max(H)<=trace(H), 1/lambda_min(H)<=||L^-1||_F^2.
// We use a factor-of-two margin. False means retain the original SVD test;
// this function never rejects a matrix, changes H, or changes the solver.
static inline bool g_condition_certified(const double* h){
    double l[36]={}, inv[36]={},trace=0;
    for(int i=0;i<6;++i){
        trace+=h[6*i+i];
        for(int j=0;j<=i;++j){
            double v=h[6*i+j];
            for(int k=0;k<j;++k)v-=l[6*i+k]*l[6*j+k];
            if(i==j){if(!(v>0)||!std::isfinite(v))return false;l[6*i+j]=std::sqrt(v);}
            else l[6*i+j]=v/l[6*j+j];
        }
    }
    double inv_trace=0;
    for(int j=0;j<6;++j)for(int i=j;i<6;++i){
        double v=i==j?1.:0.;
        for(int k=j;k<i;++k)v-=l[6*i+k]*inv[6*k+j];
        v/=l[6*i+i];inv[6*i+j]=v;inv_trace+=v*v;
    }
    double bound=trace*inv_trace;
    return std::isfinite(bound)&&bound>0&&bound<5e5;
}
