/* Per-SSD DRAM or imported GPU DMA-BUF + RC target. Offline lab SSDs.
 * No CPU per-I/O proxy. HBM ownership is tied to the importing file.
 * Device hot-unplug is not supported in this controlled experiment.
 */
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/uaccess.h>
#include <linux/nvme.h>
#include <linux/iopoll.h>
#include <linux/delay.h>
#include <linux/completion.h>
#include <linux/atomic.h>
#include <linux/dma-buf.h>
#include <linux/dma-resv.h>
#include <linux/dma-mapping.h>
#include <linux/mm.h>
#ifdef MFLASHKV_TARGET_URMA
#include <linux/inet.h>
#include <linux/random.h>
#include <ub/urma/ubcore_api.h>
#include <ub/urma/ubcore_uapi.h>
#include "mflashkv/urma_uapi.h"
#endif
#ifdef MFLASHKV_TARGET_VERBS
#include <rdma/ib_verbs.h>
#include <rdma/ib_cache.h>
#include <rdma/ib_addr.h>
#endif
#ifdef MFLASHKV_TARGET_LOCAL
#include "mflashkv/local_uapi.h"
#endif
#include "mflashkv/target_uapi.h"
#include "dma_slots.h"
#include "nvme_qos.h"

#define DEPTH 16
#define KT_DATA_CHUNKS (MFLASHKV_DATA_BYTES / MFLASHKV_DATA_CHUNK_BYTES)
static char *bdfs[MFLASHKV_MAX_TARGETS],*serials[MFLASHKV_MAX_TARGETS];
static unsigned int nbdfs,nserials;
module_param_array(bdfs,charp,&nbdfs,0400);
module_param_array(serials,charp,&nserials,0400);
#define KT_MAX_VENDORS 16
static unsigned int vendor_ids[KT_MAX_VENDORS];
static unsigned int nvendor_ids;
module_param_array(vendor_ids,uint,&nvendor_ids,0400);
MODULE_PARM_DESC(vendor_ids,"Optional NVMe PCI vendor filter (up to 16 IDs, all vendors allowed by default)");
static bool vendor_allowed(unsigned short vendor)
{
    unsigned int i;
    if(!nvendor_ids)return true;
    for(i=0;i<nvendor_ids;i++)if(vendor_ids[i]==vendor)return true;
    return false;
}
static bool hbm;
module_param(hbm,bool,0400);
#if defined(MFLASHKV_TARGET_VERBS) || defined(MFLASHKV_TARGET_URMA)
static char *hca;
module_param(hca,charp,0400);
static char *ssd_hcas[MFLASHKV_MAX_TARGETS];
static unsigned int nssd_hcas;
module_param_array(ssd_hcas,charp,&nssd_hcas,0400);
MODULE_PARM_DESC(ssd_hcas,"Target HCA for each SSD's remote QIDs; unset uses hca");
static int gid_index=-1;
module_param(gid_index,int,0400);
static unsigned int port=1,path_mtu,traffic_class;
module_param(port,uint,0400);
module_param(path_mtu,uint,0400);
module_param(traffic_class,uint,0400);
MODULE_PARM_DESC(path_mtu,"RoCE path MTU limit in bytes; 0 uses the port active MTU");
static unsigned int rd_atomic=16;
module_param(rd_atomic,uint,0400);
MODULE_PARM_DESC(rd_atomic,"Outstanding RDMA READ/ATOMIC per QP, responder and requester (1..16); the GPU side must use the same value");
#endif
/* Runtime depths share one endpoint ABI. DRAM queues and payload pools
 * are sized by each QID's actual depth; HBM buffers keep the ABI maximum. */
static unsigned int queue_depth=256;
static unsigned int queue_count=MFLASHKV_QPS;
module_param(queue_count,uint,0400);
MODULE_PARM_DESC(queue_count,"NVMe I/O queue pairs to create (1..160), default 160");
static unsigned int queue_depths[MFLASHKV_QPS],nqueue_depths;
module_param(queue_depth,uint,0400);
module_param_array(queue_depths,uint,&nqueue_depths,0400);
MODULE_PARM_DESC(queue_depth,"Default NVMe I/O queue depth (256, 512, 1024 or 2048)");
MODULE_PARM_DESC(queue_depths,"Per-QID depth overrides, starting at QID 1; zero uses default");
MODULE_PARM_DESC(hbm,"Require imported GPU DMA-BUF I/O queues and payloads; no DRAM fallback");

/* Opt-in controller arbitration. All QIDs receive an explicit non-Urgent
 * priority in WRR mode, including queues not used by the current client. */
static char *arbitration="rr";
static unsigned int queue_priorities[MFLASHKV_QPS],nqueue_priorities;
static unsigned int high_weight=16,medium_weight=1,low_weight=1,arbitration_burst;
static unsigned int active_cc[MFLASHKV_MAX_TARGETS],active_arbitration[MFLASHKV_MAX_TARGETS];
static bool use_wrr;
static u32 arbitration_feature;
static int qos_readback_get(char *buffer,const struct kernel_param *kp)
{
    const unsigned int *values=kp->arg;
    unsigned int i;
    int written=0;
    for(i=0;i<nbdfs;i++)
        written+=scnprintf(buffer+written,PAGE_SIZE-written,"%s%u",i?",":"",values[i]);
    return written;
}
static const struct kernel_param_ops qos_readback_ops={.get=qos_readback_get};
module_param(arbitration,charp,0400);
module_param_array(queue_priorities,uint,&nqueue_priorities,0400);
module_param(high_weight,uint,0400);
module_param(medium_weight,uint,0400);
module_param(low_weight,uint,0400);
module_param(arbitration_burst,uint,0400);
module_param_cb(active_cc,&qos_readback_ops,active_cc,0400);
module_param_cb(active_arbitration,&qos_readback_ops,active_arbitration,0400);
MODULE_PARM_DESC(arbitration,"rr (default) or wrr; unsupported WRR fails before controller reset");
MODULE_PARM_DESC(queue_priorities,"WRR: exactly queue_count QPRIO values starting at QID 1, 1=High or 3=Low; no Urgent");
MODULE_PARM_DESC(high_weight,"WRR High effective command credits (1..256), default 16");
MODULE_PARM_DESC(medium_weight,"WRR Medium effective command credits (1..256), default 1; no Medium queues");
MODULE_PARM_DESC(low_weight,"WRR Low effective command credits (1..256), default 1");
MODULE_PARM_DESC(arbitration_burst,"WRR AB encoding 0..7: at most 2^AB commands per SQ; 7 is unlimited");
MODULE_PARM_DESC(active_cc,"Read-only controller CC readback per initialized SSD");
MODULE_PARM_DESC(active_arbitration,"Read-only Arbitration feature readback per SSD; meaningful only for WRR");
static_assert(MFLASHKV_QOS_CC_WRR==NVME_CC_AMS_WRRU);
static_assert((MFLASHKV_QOS_HIGH<<1)==NVME_SQ_PRIO_HIGH);
static_assert((MFLASHKV_QOS_LOW<<1)==NVME_SQ_PRIO_LOW);


#ifdef MFLASHKV_TARGET_VERBS
struct kt_mr {
    struct ib_mr *mr;
    dma_addr_t dma;
    size_t bytes;
    int access;
    bool mapped,mmio;
};
#endif
struct kt_hbm_map {
    struct dma_buf_attachment *attachment;
    struct sg_table *sgt;
    bool pinned;
};
struct kt_target {
    struct pci_dev *ssd;
    void __iomem *bar;
    void *admin,*queues;
    dma_addr_t admin_dma,queues_dma,sq_dma,cq_dma;
    size_t queue_bytes,pool_bytes;
    void *data[KT_DATA_CHUNKS];
    dma_addr_t data_dma[KT_DATA_CHUNKS],data_nic[KT_DATA_CHUNKS];
    unsigned int data_chunks,data_nic_mapped;
    u16 atail,ahead,acid;
    u8 aphase;
    bool admin_desynced; /* Shared admin queue: cleared by controller teardown. */
    bool enabled,claimed,running,held;
    u32 state,registered,setup_wrs,admin_result;
    atomic_t faulted; /* Callback may run without target_lock; sticky until teardown. */
#ifdef MFLASHKV_TARGET_URMA
    struct ubcore_device *ubdev;
    struct ubcore_target_seg *segments[MFLASHKV_URMA_REGIONS];
    struct mflashkv_urma_endpoint urma_ep;
#elif defined(MFLASHKV_TARGET_VERBS)
    struct ib_device *ibdev;
    struct ib_pd *pd;
    struct ib_cq *cq;
    struct ib_qp *qp;
    struct kt_mr regions[5];
#endif
#ifdef MFLASHKV_TARGET_LOCAL
    struct mflashkv_local_ipc ipc;
    bool has_ipc,local_claimed;
#endif
    struct dma_buf *hbm_buffer;
    struct kt_hbm_map hbm_ssd,hbm_nic;
    struct file *hbm_owner;
    struct mflashkv_endpoint ep;
};
static struct kt_target targets[MFLASHKV_MAX_TARGETS][MFLASHKV_QPS];
/* initialized groups and actual NVMe I/O queue pairs are distinct in HBM mode. */
static unsigned int created[MFLASHKV_MAX_TARGETS],live_qps[MFLASHKV_MAX_TARGETS];
static DEFINE_MUTEX(target_lock);
enum target_lifecycle { INITIALIZING, READY, RECOVERY_ONLY, DEAD };
static enum target_lifecycle lifecycle=INITIALIZING;

static bool valid_depth(unsigned int depth)
{
    return depth==256 || depth==512 || depth==1024 || depth==2048;
}
static unsigned int qid_depth(unsigned int j)
{
    return (j<nqueue_depths && queue_depths[j])?queue_depths[j]:queue_depth;
}
static size_t chunk_bytes(const struct kt_target *t,unsigned int i)
{
    return min_t(size_t,MFLASHKV_DATA_CHUNK_BYTES,t->pool_bytes-(size_t)i*MFLASHKV_DATA_CHUNK_BYTES);
}
/* One contiguous, pinnable allocation and one SSD DMA mapping per queue area or slot chunk. */
static int alloc_dram(struct device *dev,size_t bytes,int fill,void **cpu,dma_addr_t *dma)
{
    unsigned int order=get_order(bytes);
    struct page *page=alloc_pages_node(dev_to_node(dev),GFP_KERNEL|__GFP_COMP,order);
    int ret;
    if(!page)return -ENOMEM;
    memset(page_address(page),fill,bytes);
    *dma=dma_map_page(dev,page,0,bytes,DMA_BIDIRECTIONAL);
    ret=dma_mapping_error(dev,*dma);
    if(ret)goto free;
    /* Accelerators and the SSD share these pages without host cache or bounce-buffer sync. */
    if(dma_need_sync(dev,*dma)) {
        dma_unmap_page(dev,*dma,bytes,DMA_BIDIRECTIONAL);
        ret=-EOPNOTSUPP;
        goto free;
    }
    *cpu=page_address(page);
    return 0;
free:
    __free_pages(page,order);
    return ret;
}
static void free_dram(struct device *dev,size_t bytes,void *cpu,dma_addr_t dma)
{
    dma_unmap_page(dev,dma,bytes,DMA_BIDIRECTIONAL);
    __free_pages(virt_to_page(cpu),get_order(bytes));
}
static int wait_ready(struct kt_target *t,bool on)
{
    u32 s;
    return readl_poll_timeout(t->bar+NVME_REG_CSTS,s,
        s!=~0U && !!(s&NVME_CSTS_RDY)==on,1000,10000000);
}
static int admin_submit(struct kt_target *t,struct nvme_command *cmd)
{
    struct nvme_completion *cq=t->admin+PAGE_SIZE;
    unsigned long end=jiffies+msecs_to_jiffies(5000);
    u16 cid,status;
    if(t->admin_desynced)return -EIO;
    cid=++t->acid;
    cmd->common.command_id=cpu_to_le16(cid);
    ((struct nvme_command*)t->admin)[t->atail]=*cmd;
    dma_wmb();t->atail=(t->atail+1)%DEPTH;
    writel(t->atail,t->bar+NVME_REG_DBS);
    do {
        status=le16_to_cpu(READ_ONCE(cq[t->ahead].status));
        if((status&1)==t->aphase)break;
        if(time_after(jiffies,end)){t->admin_desynced=true;return -ETIMEDOUT;}
        usleep_range(50,100);
    } while(1);
    dma_rmb();
    if(le16_to_cpu(cq[t->ahead].command_id)!=cid){t->admin_desynced=true;return -EIO;}
    t->admin_result=le32_to_cpu(cq[t->ahead].result.u32);
    if(++t->ahead==DEPTH){t->ahead=0;t->aphase^=1;}
    writel(t->ahead,t->bar+NVME_REG_DBS+t->ep.db_stride);
    return (status>>1)?-EIO:0;
}
static int create_io_queues(struct kt_target *controller,struct kt_target *q)
{
    struct nvme_command cmd={};
    int ret;
    cmd.create_cq.opcode=nvme_admin_create_cq;
    cmd.create_cq.prp1=cpu_to_le64(q->cq_dma);cmd.create_cq.cqid=cpu_to_le16(q->ep.qid);
    cmd.create_cq.qsize=cpu_to_le16(q->ep.depth-1);
    cmd.create_cq.cq_flags=cpu_to_le16(NVME_QUEUE_PHYS_CONTIG);
    ret=admin_submit(controller,&cmd);if(ret)return ret;
    memset(&cmd,0,sizeof(cmd));cmd.create_sq.opcode=nvme_admin_create_sq;
    cmd.create_sq.prp1=cpu_to_le64(q->sq_dma);
    cmd.create_sq.sqid=cpu_to_le16(q->ep.qid);cmd.create_sq.cqid=cpu_to_le16(q->ep.qid);
    cmd.create_sq.qsize=cpu_to_le16(q->ep.depth-1);
    cmd.create_sq.sq_flags=cpu_to_le16(mflashkv_qos_sq_flags(use_wrr,
        use_wrr?queue_priorities[q->ep.qid-1]:0));
    /* On failure the controller may still own the CQ: STOP must precede unmap. */
    return admin_submit(controller,&cmd);
}
static int nvme_start(struct kt_target *t,unsigned int index)
{
    struct pci_dev *pdev=NULL;
    unsigned int fmt,j;
    struct nvme_command cmd={};
    struct nvme_id_ctrl *ctrl;
    struct nvme_id_ns *ns;
    const struct nvme_lbaf *lbaf;
    char serial[21]={};
    u64 cap;
    unsigned int max_depth=0;
    int ret;
    lockdep_assert_held(&target_lock);
    for(j=0;j<queue_count;j++)max_depth=max(max_depth,qid_depth(j));
    for_each_pci_dev(pdev)
        if(!strcasecmp(pci_name(pdev),bdfs[index]))break;
    t->ssd=pdev;
    if(!t->ssd)return -ENODEV;
    if(t->ssd->driver || !vendor_allowed(t->ssd->vendor) ||
       t->ssd->class!=PCI_CLASS_STORAGE_EXPRESS)return -EBUSY;
    ret=pci_enable_device_mem(t->ssd);if(ret)return ret;t->enabled=true;
    ret=pci_request_region(t->ssd,0,"mflashkv_target");if(ret)return ret;t->claimed=true;
    ret=dma_set_mask_and_coherent(&t->ssd->dev,DMA_BIT_MASK(64));if(ret)return ret;
    t->bar=pci_iomap(t->ssd,0,0);if(!t->bar)return -ENOMEM;
    cap=readq(t->bar+NVME_REG_CAP);
    if(use_wrr) {
        ret=mflashkv_qos_check_cap(cap);
        if(ret) {
            pr_err("mflashkv_target: %s CAP=%#llx does not support WRR; controller not reset\n",
                   bdfs[index],cap);
            return ret;
        }
    }
    t->ep.db_stride=4U<<NVME_CAP_STRIDE(cap);
    if(NVME_CAP_MQES(cap)<max_depth-1)
        pr_err("mflashkv_target: %s supports %llu entries per queue, below depth %u\n",
               bdfs[index],NVME_CAP_MQES(cap)+1ULL,max_depth);
    if(PAGE_SIZE!=4096 || NVME_CAP_MPSMIN(cap) || NVME_CAP_MQES(cap)<max_depth-1 ||
       !(NVME_CAP_CSS(cap)&1) || pci_resource_len(t->ssd,0)<4096+2*(queue_count+1)*t->ep.db_stride)return -EINVAL;
    /* Native driver was removed by the guarded controller tool. Quiesce inherited state. */
    __module_get(THIS_MODULE);t->held=true;t->running=true;
    writel(0,t->bar+NVME_REG_CC);ret=wait_ready(t,false);if(ret)return ret;
    t->running=false;
    t->admin=dma_alloc_coherent(&t->ssd->dev,3*PAGE_SIZE,&t->admin_dma,GFP_KERNEL);
    if(!t->admin)return -ENOMEM;
    memset(t->admin,0,3*PAGE_SIZE);
    t->aphase=1;
    pci_set_master(t->ssd);
    writel(~0U,t->bar+NVME_REG_INTMS);
    writel((DEPTH-1)|((DEPTH-1)<<16),t->bar+NVME_REG_AQA);
    writeq(t->admin_dma,t->bar+NVME_REG_ASQ);
    writeq(t->admin_dma+PAGE_SIZE,t->bar+NVME_REG_ACQ);
    t->running=true;
    writel(NVME_CC_ENABLE|(6U<<16)|(4U<<20)|(use_wrr?NVME_CC_AMS_WRRU:0),
           t->bar+NVME_REG_CC);
    ret=wait_ready(t,true);if(ret)return ret;
    active_cc[index]=readl(t->bar+NVME_REG_CC);
    if(use_wrr && (active_cc[index]&(7U<<NVME_CC_AMS_SHIFT))!=NVME_CC_AMS_WRRU)
        return -EIO;
    cmd.identify.opcode=nvme_admin_identify;cmd.identify.cns=NVME_ID_CNS_CTRL;
    cmd.identify.dptr.prp1=cpu_to_le64(t->admin_dma+2*PAGE_SIZE);
    ret=admin_submit(t,&cmd);if(ret)return ret;
    ctrl=t->admin+2*PAGE_SIZE;memcpy(serial,ctrl->sn,20);strim(serial);
    if(strcmp(serial,serials[index]))return -ENODEV;
    memset(ctrl,0,PAGE_SIZE);cmd.identify.cns=NVME_ID_CNS_NS;cmd.identify.nsid=cpu_to_le32(1);
    ret=admin_submit(t,&cmd);if(ret)return ret;
    ns=(void*)ctrl;
    /* FLBAS bits 6:5 and 3:0 select one of 64 formats in the Identify page.
     * Older kernel headers declare only the first 16 entries. */
    fmt=(ns->flbas & 0x0f) | ((ns->flbas & 0x60) >> 1);
    lbaf=(void*)ns+offsetof(struct nvme_id_ns,lbaf)+fmt*sizeof(*lbaf);
    if(ns->dps || lbaf->ms || lbaf->ds<9 || lbaf->ds>12)return -EINVAL;
    t->ep.lba_bytes=1U<<lbaf->ds;t->ep.ns_blocks=le64_to_cpu(ns->nsze);
    if(use_wrr) {
        memset(&cmd,0,sizeof(cmd));cmd.features.opcode=nvme_admin_set_features;
        cmd.features.fid=cpu_to_le32(NVME_FEAT_ARBITRATION);
        cmd.features.dword11=cpu_to_le32(arbitration_feature);
        ret=admin_submit(t,&cmd);if(ret)return ret;
        memset(&cmd,0,sizeof(cmd));cmd.features.opcode=nvme_admin_get_features;
        cmd.features.fid=cpu_to_le32(NVME_FEAT_ARBITRATION); /* SEL=0: current. */
        ret=admin_submit(t,&cmd);if(ret)return ret;
        active_arbitration[index]=t->admin_result;
        if(active_arbitration[index]!=arbitration_feature) {
            pr_err("mflashkv_target: %s Arbitration requested=%#x readback=%#x\n",
                   bdfs[index],arbitration_feature,active_arbitration[index]);
            return -EIO;
        }
    }
    memset(&cmd,0,sizeof(cmd));cmd.features.opcode=nvme_admin_set_features;
    cmd.features.fid=cpu_to_le32(NVME_FEAT_NUM_QUEUES);
    cmd.features.dword11=cpu_to_le32((queue_count-1)|((queue_count-1)<<16));
    ret=admin_submit(t,&cmd);if(ret)return ret;
    if((t->admin_result&65535)<queue_count-1 || (t->admin_result>>16)<queue_count-1)return -ENOSPC;
    for(j=0;j<queue_count;j++) {
        struct kt_target *q=&targets[index][j];
        q->ssd=t->ssd;q->bar=t->bar;
        q->ep.abi=MFLASHKV_ABI;q->ep.qid=j+1;
        q->ep.depth=qid_depth(j);
        q->ep.buffer_slots=q->ep.depth;q->ep.nsid=1;
        q->ep.db_stride=t->ep.db_stride;q->ep.lba_bytes=t->ep.lba_bytes;q->ep.ns_blocks=t->ep.ns_blocks;
        q->ep.buffer_kind=hbm?MFLASHKV_BUFFER_HBM:MFLASHKV_BUFFER_DRAM;
        if(hbm) {
            q->pool_bytes=MFLASHKV_DATA_BYTES;
        } else {
            const size_t sq_bytes=(size_t)q->ep.depth*64;
            unsigned int slots=0,c;
            q->queue_bytes=sq_bytes+(size_t)q->ep.depth*16;
            ret=alloc_dram(&t->ssd->dev,q->queue_bytes,0,&q->queues,&q->queues_dma);
            if(ret)return ret;
            q->sq_dma=q->queues_dma;q->cq_dma=q->queues_dma+sq_bytes;
            q->pool_bytes=(size_t)q->ep.buffer_slots*4096;
            for(c=0;(size_t)c*MFLASHKV_DATA_CHUNK_BYTES<q->pool_bytes;c++) {
                const size_t bytes=chunk_bytes(q,c);
                ret=alloc_dram(&t->ssd->dev,bytes,0xa5,&q->data[c],&q->data_dma[c]);
                if(ret)return ret;
                q->data_chunks++;
                ret=mflashkv_append_dma_slots(q->ep.data_dma,&slots,MFLASHKV_DEPTH,q->data_dma[c],bytes);
                if(ret)return ret;
            }
            ret=create_io_queues(t,q);if(ret)return ret;
            live_qps[index]++;
        }
        created[index]++;
    }
    return 0;
}

/* Pin the bounded staging allocation for its entire hardware lifetime. The
 * exporter may notify before pin/after unpin, when no mapped DMA is active. */
static void hbm_move_notify(struct dma_buf_attachment *attachment)
{
    struct kt_hbm_map *map=attachment->importer_priv;
    WARN_ON_ONCE(map->sgt);
}
static const struct dma_buf_attach_ops hbm_attach_ops={
    .allow_peer2peer=true,.move_notify=hbm_move_notify
};
static int hbm_map(struct dma_buf *buffer,struct device *device,struct kt_hbm_map *map)
{
    int ret;
    map->attachment=dma_buf_dynamic_attach(buffer,device,&hbm_attach_ops,map);
    if(IS_ERR(map->attachment)){ret=PTR_ERR(map->attachment);map->attachment=NULL;return ret;}
    ret=dma_resv_lock(buffer->resv,NULL);
    if(ret)goto detach;
    ret=dma_buf_pin(map->attachment);
    if(ret){dma_resv_unlock(buffer->resv);goto detach;}
    map->pinned=true;
    map->sgt=dma_buf_map_attachment(map->attachment,DMA_BIDIRECTIONAL);
    if(!IS_ERR(map->sgt)){dma_resv_unlock(buffer->resv);return 0;}
    ret=PTR_ERR(map->sgt);map->sgt=NULL;
    dma_buf_unpin(map->attachment);map->pinned=false;
    dma_resv_unlock(buffer->resv);
detach:
    dma_buf_detach(buffer,map->attachment);map->attachment=NULL;return ret;
}
static void hbm_unmap(struct dma_buf *buffer,struct kt_hbm_map *map)
{
    if(!map->attachment)return;
    if(map->sgt || map->pinned) {
        dma_resv_lock(buffer->resv,NULL);
        if(map->sgt)dma_buf_unmap_attachment(map->attachment,map->sgt,DMA_BIDIRECTIONAL);
        map->sgt=NULL;
        if(map->pinned)dma_buf_unpin(map->attachment);
        map->pinned=false;
        dma_resv_unlock(buffer->resv);
    }
    dma_buf_detach(buffer,map->attachment);map->attachment=NULL;
}
static int set_hbm(struct file *owner,const struct mflashkv_hbm_request *r)
{
    struct kt_target *t;
    struct scatterlist *sg;
    unsigned int i,slots=0;
    __u64 *dma;
    size_t remaining=MFLASHKV_HBM_BYTES;
    int ret;
    if(!hbm || r->reserved || r->dma_buf_fd<0 || r->index>=nbdfs ||
       !r->qid || r->qid>queue_count)return -EINVAL;
    t=&targets[r->index][r->qid-1];
    if(!t->ssd || created[r->index]!=queue_count)return -ENODEV;
    for(i=0;i<queue_count;i++)
        if(targets[r->index][i].hbm_owner && targets[r->index][i].hbm_owner!=owner)return -EBUSY;
    if(t->state!=MFLASHKV_NVME_READY || t->hbm_buffer)return -EBUSY;
    dma=kmalloc_array(MFLASHKV_HBM_PAGES,sizeof(*dma),GFP_KERNEL);
    if(!dma)return -ENOMEM;
    t->hbm_buffer=dma_buf_get(r->dma_buf_fd);
    if(IS_ERR(t->hbm_buffer)){ret=PTR_ERR(t->hbm_buffer);t->hbm_buffer=NULL;goto free;}
    if(t->hbm_buffer->size!=MFLASHKV_HBM_BYTES){ret=-EINVAL;goto fail;}
    ret=hbm_map(t->hbm_buffer,&t->ssd->dev,&t->hbm_ssd);if(ret)goto fail;
    for_each_sg(t->hbm_ssd.sgt->sgl,sg,t->hbm_ssd.sgt->nents,i) {
        size_t take=min_t(size_t,remaining,sg_dma_len(sg));
        /* Exporters may map trailing GPU-page padding beyond the logical FD. */
        ret=mflashkv_append_dma_slots(dma,&slots,MFLASHKV_HBM_PAGES,
                                  sg_dma_address(sg),take);
        if(ret)goto fail;
        remaining-=take;
        if(!remaining)break;
    }
    if(remaining || slots!=MFLASHKV_HBM_PAGES){ret=-EINVAL;goto fail;}
    ret=mflashkv_contiguous_dma_slots(dma,slots,0,MFLASHKV_SQ_BYTES/PAGE_SIZE);
    if(!ret)ret=mflashkv_contiguous_dma_slots(dma,slots,MFLASHKV_SQ_BYTES/PAGE_SIZE,MFLASHKV_CQ_BYTES/PAGE_SIZE);
    if(ret)goto fail;
    t->sq_dma=dma[0];t->cq_dma=dma[MFLASHKV_SQ_BYTES/PAGE_SIZE];
    memcpy(t->ep.data_dma,dma+MFLASHKV_QUEUE_BYTES/PAGE_SIZE,sizeof(t->ep.data_dma));
    t->hbm_owner=owner;
    kfree(dma);
    return 0;
fail:
    hbm_unmap(t->hbm_buffer,&t->hbm_ssd);
    dma_buf_put(t->hbm_buffer);t->hbm_buffer=NULL;
    memset(t->ep.data_dma,0,sizeof(t->ep.data_dma));
free:
    kfree(dma);return ret;
}
#ifdef MFLASHKV_TARGET_LOCAL
static int prepare_hbm_queue(struct kt_target *q,unsigned int index)
{
    int ret;
    if(!hbm)return 0; /* DRAM queues were created at controller startup. */
    if(!q->hbm_owner)return -ENODATA;
    ret=create_io_queues(&targets[index][0],q);
    if(!ret)live_qps[index]++;
    return ret;
}
#include "transport_local.h"
#endif
#ifdef MFLASHKV_TARGET_URMA
#include "transport_urma.h"
#elif defined(MFLASHKV_TARGET_VERBS)
#include "transport_verbs.h"
#else
static u32 target_state(struct kt_target *q) { return q->state; }
#endif
static int target_stop(unsigned int index)
{
    struct kt_target *t=&targets[index][0];
    bool held=t->held;
    unsigned int i;
    int ret;
    lockdep_assert_held(&target_lock);
#ifdef MFLASHKV_TARGET_LOCAL
    /* A live local mapping pins the controller. Check all QIDs before touching any peer. */
    for(i=0;i<queue_count;i++)if(targets[index][i].local_claimed)return -EBUSY;
#endif
#if defined(MFLASHKV_TARGET_VERBS) || defined(MFLASHKV_TARGET_URMA)
    for(i=0;i<queue_count;i++){ret=transport_stop(&targets[index][i]);if(ret)return ret;}
#endif
    if(t->running) {
        writel(0,t->bar+NVME_REG_CC);ret=wait_ready(t,false);pci_clear_master(t->ssd);
        if(ret){ret=pci_reset_function(t->ssd);if(ret)return ret;}
        if(!pci_wait_for_pending_transaction(t->ssd))return -EBUSY;
        t->running=false;
    }
    for(i=0;i<queue_count;i++) {
        struct kt_target *q=&targets[index][i];
        unsigned int c;
        if(q->hbm_buffer) {
            hbm_unmap(q->hbm_buffer,&q->hbm_ssd);
            dma_buf_put(q->hbm_buffer);q->hbm_buffer=NULL;
        }
        for(c=0;c<q->data_chunks;c++)
            free_dram(&t->ssd->dev,chunk_bytes(q,c),q->data[c],q->data_dma[c]);
        q->data_chunks=0;
        if(q->queues){free_dram(&t->ssd->dev,q->queue_bytes,q->queues,q->queues_dma);q->queues=NULL;}
    }
    if(t->admin)dma_free_coherent(&t->ssd->dev,3*PAGE_SIZE,t->admin,t->admin_dma);
    if(t->bar)pci_iounmap(t->ssd,t->bar);
    if(t->claimed)pci_release_region(t->ssd,0);
    if(t->enabled)pci_disable_device(t->ssd);
    if(t->ssd)pci_dev_put(t->ssd);
    memset(targets[index],0,sizeof(targets[index]));created[index]=0;live_qps[index]=0;
    active_cc[index]=0;active_arbitration[index]=0;
    if(held)module_put(THIS_MODULE);
    return 0;
}
static long target_ioctl(struct file *f,unsigned int cmd,unsigned long arg)
{
    struct mflashkv_request *r;
    struct kt_target *t;
    int ret=0;
    if(!capable(CAP_SYS_RAWIO))return -EPERM;
#ifdef MFLASHKV_TARGET_LOCAL
    if(cmd==MFLASHKV_LOCAL_SET_HBM)return local_set_hbm(f,arg);
#ifndef MFLASHKV_TARGET_VERBS
    if(cmd!=MFLASHKV_QUERY && cmd!=MFLASHKV_STOP &&
       cmd!=MFLASHKV_LOCAL_QUERY && cmd!=MFLASHKV_LOCAL_CLAIM)return -EOPNOTSUPP;
#endif
#elif defined(MFLASHKV_TARGET_URMA)
    if(cmd==MFLASHKV_URMA_PREPARE)return urma_prepare_ioctl(arg);
    if(cmd==MFLASHKV_PREPARE || cmd==MFLASHKV_CONNECT)return -EOPNOTSUPP;
#endif
    if(cmd==MFLASHKV_SET_HBM) {
        struct mflashkv_hbm_request request;
        if(copy_from_user(&request,(void __user*)arg,sizeof(request)))return -EFAULT;
        mutex_lock(&target_lock);
        ret=lifecycle==READY?set_hbm(f,&request):-ENODEV;
        mutex_unlock(&target_lock);return ret;
    }
    /* The endpoint includes all per-slot DMA addresses; keep it off the stack. */
    r=memdup_user((void __user*)arg,sizeof(*r));if(IS_ERR(r))return PTR_ERR(r);
    if(r->index>=nbdfs || (cmd!=MFLASHKV_STOP && (!r->qid || r->qid>queue_count))){ret=-EINVAL;goto free;}
    mutex_lock(&target_lock);
    if(lifecycle==DEAD || lifecycle==INITIALIZING){ret=-ENODEV;goto out;}
    if(cmd==MFLASHKV_STOP){ret=target_stop(r->index);goto out;}
    if(lifecycle==RECOVERY_ONLY && cmd!=MFLASHKV_QUERY){ret=-EIO;goto out;}
    t=&targets[r->index][r->qid-1];
    if(!t->ssd || created[r->index]!=queue_count){ret=-ENODEV;goto out;}
    switch(cmd) {
    case MFLASHKV_QUERY: break;
#ifdef MFLASHKV_TARGET_LOCAL
    case MFLASHKV_LOCAL_QUERY: {
        struct mflashkv_local_claim __user *query=(void __user *)arg;
        if(hbm) {
            if(!t->hbm_owner || !t->has_ipc){ret=-ENODATA;break;}
            if(copy_to_user(query->ipc.gpu_uuid,t->ipc.gpu_uuid,sizeof(t->ipc.gpu_uuid)))ret=-EFAULT;
        }
        break;
    }
    case MFLASHKV_LOCAL_CLAIM:
        ret=local_claim(f,t,r->index,(void __user *)arg);
        break;
#endif
#ifdef MFLASHKV_TARGET_VERBS
    case MFLASHKV_PREPARE: {
        const char *target_hca=nssd_hcas?ssd_hcas[r->index]:hca;
        if(t->state!=MFLASHKV_NVME_READY){ret=-EBUSY;break;}
        if(!target_hca){ret=-ENODEV;break;}
        ret=prepare_hbm_queue(t,r->index);
        if(!ret)ret=transport_prepare(t,target_hca);
        if(ret)t->state=MFLASHKV_FAULTED;
        break;
    }
    case MFLASHKV_CONNECT:
        ret=transport_connect(t,&r->endpoint);
        break;
#endif
    default: ret=-ENOTTY; break;
    }
    if(ret)goto out;
    r->state=target_state(t);r->endpoint=t->ep;r->registered_mrs=t->registered;r->setup_wrs=t->setup_wrs;
    r->created_qps=live_qps[r->index];r->initialized_qps=created[r->index];
    if(copy_to_user((void __user*)arg,r,sizeof(*r)))ret=-EFAULT;
out:
    mutex_unlock(&target_lock);
free:
    kfree(r);return ret;
}
static int target_release(struct inode *inode,struct file *file)
{
    unsigned int i,j;
    int ret=0;
    mutex_lock(&target_lock);
#ifdef MFLASHKV_TARGET_LOCAL
    /* The file's last reference includes any surviving VMAs. */
    if(file->private_data) {
        struct kt_target *q=file->private_data;
        q->local_claimed=false;
        q->state=MFLASHKV_LOCAL_RETIRED;
    }
#endif
    for(i=0;i<nbdfs;i++)for(j=0;j<queue_count;j++)
        if(targets[i][j].hbm_owner==file) {
            ret=target_stop(i);
            if(ret) {
                unsigned int k;
                /* A closed file pointer must never be kept as an owner token. */
                for(k=0;k<queue_count;k++)if(targets[i][k].hbm_owner==file)
                    targets[i][k].hbm_owner=NULL;
                pr_err("mflashkv_target: HBM owner closed, stop failed %d; mappings retained\n",ret);
            }
            break;
        }
    mutex_unlock(&target_lock);return ret;
}
static int target_open(struct inode *inode,struct file *file)
{
    /* misc_open holds misc_mtx. Device operations take target_lock in ioctl. */
    enum target_lifecycle state=READ_ONCE(lifecycle);
    file->private_data=NULL;
    if(state==INITIALIZING)return -EAGAIN;
    if(state==DEAD)return -ENODEV;
    return nonseekable_open(inode,file);
}
static const struct file_operations target_fops={.owner=THIS_MODULE,.open=target_open,.release=target_release,
#ifdef MFLASHKV_TARGET_LOCAL
    .mmap=local_mmap,
#endif
    .unlocked_ioctl=target_ioctl};
static struct miscdevice target_misc={.minor=MISC_DYNAMIC_MINOR,.name="mflashkv_target",.fops=&target_fops,.mode=0600};
static int __init target_init(void)
{
    int ret,stop_error=0;
    unsigned int i,j;
#ifdef MFLASHKV_TARGET_URMA
    if(hbm || nssd_hcas)return -EOPNOTSUPP;
    {
        union ubcore_eid eid;
        if(!hca || !urma_eid || !in6_pton(urma_eid,-1,eid.raw,-1,NULL))return -EINVAL;
    }
#elif defined(MFLASHKV_TARGET_VERBS)
    if(gid_index < -1 || gid_index>255 || (hca || nssd_hcas)!=(gid_index>=0))return -EINVAL;
#endif
    if(!queue_count || queue_count>MFLASHKV_QPS || nqueue_depths>queue_count)return -EINVAL;
    if(!nbdfs || nbdfs!=nserials)return -EINVAL;
    for(i=0;i<nvendor_ids;i++)if(!vendor_ids[i] || vendor_ids[i]>0xfffe)return -EINVAL;
    if(!strcmp(arbitration,"wrr"))use_wrr=true;
    else if(strcmp(arbitration,"rr"))return -EINVAL;
    ret=mflashkv_qos_config(use_wrr,queue_priorities,nqueue_priorities,queue_count,
        high_weight,medium_weight,low_weight,arbitration_burst,&arbitration_feature);
    if(ret)return ret;
#if defined(MFLASHKV_TARGET_VERBS) || defined(MFLASHKV_TARGET_URMA)
    if((!nssd_hcas && hca && !*hca) || !port || port>255 || traffic_class>255 ||
       (path_mtu && !mflashkv_valid_path_mtu(path_mtu)))return -EINVAL;
    if(nssd_hcas) {
        if(nssd_hcas!=nbdfs)return -EINVAL;
        for(i=0;i<nssd_hcas;i++) {
            if(!ssd_hcas[i] || !*ssd_hcas[i] || strlen(ssd_hcas[i])>=64)return -EINVAL;
            for(j=0;j<i;j++)if(!strcmp(ssd_hcas[i],ssd_hcas[j]))return -EINVAL;
        }
    }
#endif
    if(!valid_depth(queue_depth))return -EINVAL;
    for(i=0;i<nqueue_depths;i++)
        if(queue_depths[i] && !valid_depth(queue_depths[i]))return -EINVAL;
    for(i=0;i<nbdfs;i++) {
        if(!serials[i] || !*serials[i] || strlen(serials[i])>20)return -EINVAL;
        for(j=0;j<i;j++)if(!strcasecmp(bdfs[i],bdfs[j]))return -EINVAL;
    }
    mutex_lock(&target_lock);
    ret=misc_register(&target_misc);if(ret)goto unlock;
    for(i=0;i<nbdfs;i++) {
        ret=nvme_start(&targets[i][0],i);
        if(ret)goto fail;
        pr_info("mflashkv_target: index=%u SSD=%s initialized=%u groups, created=%u NVMe QPs, default depth=%u, overrides=%u, ABI max=%u\n",i,bdfs[i],created[i],live_qps[i],queue_depth,nqueue_depths,MFLASHKV_DEPTH);
#if defined(MFLASHKV_TARGET_VERBS) || defined(MFLASHKV_TARGET_URMA)
        if(hca || nssd_hcas)pr_info("mflashkv_target: index=%u target_hca=%s\n",i,nssd_hcas?ssd_hcas[i]:hca);
#endif
        pr_info("mflashkv_target: index=%u arbitration=%s CC=%#x feature=%#x High/Medium/Low=%u/%u/%u AB=%u\n",
                i,arbitration,active_cc[i],active_arbitration[i],
                high_weight,medium_weight,low_weight,arbitration_burst);
    }
    WRITE_ONCE(lifecycle,READY);
    mutex_unlock(&target_lock);
    return 0;
fail:
    pr_err("mflashkv_target: setup index=%u failed %d\n",i,ret);
    for(j=0;j<nbdfs;j++)if(target_stop(j))stop_error=1;
    if(stop_error){
        WRITE_ONCE(lifecycle,RECOVERY_ONLY);
        pr_err("mflashkv_target: cannot quiesce; module/resources retained, use MFLASHKV_STOP\n");
        mutex_unlock(&target_lock);return 0;
    }
    WRITE_ONCE(lifecycle,DEAD);
    mutex_unlock(&target_lock);
    misc_deregister(&target_misc);return ret;
unlock:
    mutex_unlock(&target_lock);return ret;
}
static void __exit target_exit(void){misc_deregister(&target_misc);}
module_init(target_init);
module_exit(target_exit);
MODULE_LICENSE("Dual MIT/GPL");
MODULE_DESCRIPTION("NVMe target with per-queue DRAM or GPU staging");
/* OFED backports the string-taking MODULE_IMPORT_NS to older kernels. */
MODULE_INFO(import_ns,"DMA_BUF");
