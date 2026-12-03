#pragma once
#include <hggc_fp8.h>
using __nv_fp8_storage_t = __hg_fp8_storage_t;
using __nv_fp8x2_storage_t = __hg_fp8x2_storage_t;
using __nv_fp8x4_storage_t = __hg_fp8x4_storage_t;
using __nv_fp8_e4m3 = __hg_fp8_e4m3;
using __nv_fp8_e5m2 = __hg_fp8_e5m2;
using __nv_fp8x2_e4m3 = __hg_fp8x2_e4m3;
using __nv_fp8x2_e5m2 = __hg_fp8x2_e5m2;
#define __NV_NOSAT __HG_NOSAT
#define __NV_SATFINITE __HG_SATFINITE
#define __NV_E4M3 __HG_E4M3
#define __NV_E5M2 __HG_E5M2
#define __nv_cvt_float_to_fp8 __hg_cvt_float_to_fp8
#define __nv_cvt_float2_to_fp8x2 __hg_cvt_float2_to_fp8x2
