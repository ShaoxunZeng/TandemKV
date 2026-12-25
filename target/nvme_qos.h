#pragma once
#ifdef __KERNEL__
#include <linux/errno.h>
#else
#include <errno.h>
#endif

/* NVMe Base: CAP.AMS bit 0, CC.AMS=1, Create SQ QPRIO in bits 2:1. */
#define MFLASHKV_QOS_CAP_WRR (1ULL << 17)
#define MFLASHKV_QOS_CC_WRR (1U << 11)
#define MFLASHKV_QOS_HIGH 1U
#define MFLASHKV_QOS_LOW 3U

static inline int mflashkv_qos_check_cap(unsigned long long cap)
{
    if(cap==~0ULL)return -ENODEV;
    return cap&MFLASHKV_QOS_CAP_WRR?0:-EOPNOTSUPP;
}

/* Weights are effective command credits (1..256); the feature fields are
 * zero based. AB is the encoded exponent 0..7, where 7 means no limit. */
static inline int mflashkv_qos_config(unsigned int wrr,const unsigned int *priorities,
    unsigned int count,unsigned int qids,unsigned int high,unsigned int medium,
    unsigned int low,unsigned int burst,unsigned int *feature)
{
    unsigned int i;
    if(wrr>1 || !feature || !high || high>256 || !medium || medium>256 ||
       !low || low>256 || burst>7)return -EINVAL;
    if(!wrr) {
        if(count || high!=16 || medium!=1 || low!=1 || burst)return -EINVAL;
        *feature=0;
        return 0;
    }
    if(!priorities || !qids || count!=qids)return -EINVAL;
    for(i=0;i<count;i++)
        if(priorities[i]!=MFLASHKV_QOS_HIGH && priorities[i]!=MFLASHKV_QOS_LOW)return -EINVAL;
    *feature=((high-1)<<24)|((medium-1)<<16)|((low-1)<<8)|burst;
    return 0;
}

static inline unsigned int mflashkv_qos_sq_flags(unsigned int wrr,unsigned int priority)
{
    /* RR keeps the legacy PC-only flags. WRR accepts only validated High/Low. */
    return 1U|(wrr?priority<<1:0U);
}
