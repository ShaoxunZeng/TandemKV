/* Included after the common NVMe owner and DMA-BUF helpers. */
static int prepare_hbm_mr(struct kt_target *t,unsigned int index,size_t skip,
                          size_t bytes,int access,struct mflashkv_region *ep)
{
    struct kt_mr *r=&t->regions[index];
    struct scatterlist *sg,*slice;
    unsigned int offset=0,i,n=0;
    size_t remaining=bytes;
    int ret;
    /* Build a bounded MR for just this SQ/CQ/data range of the GPU allocation. */
    if(!t->hbm_nic.sgt->nents)return -EINVAL;
    slice=kcalloc(t->hbm_nic.sgt->nents,sizeof(*slice),GFP_KERNEL);
    if(!slice)return -ENOMEM;
    sg_init_table(slice,t->hbm_nic.sgt->nents);
    for_each_sg(t->hbm_nic.sgt->sgl,sg,t->hbm_nic.sgt->nents,i) {
        struct mflashkv_dma_slice part;
        ret=mflashkv_slice_dma_segment(sg_dma_address(sg),sg_dma_len(sg),skip,remaining,&part);
        if(ret)goto free;
        skip=part.skip;remaining=part.remaining;
        if(!part.bytes)continue;
        sg_dma_address(&slice[n])=part.address;
        sg_dma_len(&slice[n++])=part.bytes;
        if(!remaining)break;
    }
    if(remaining || !n){ret=-EINVAL;goto free;}
    sg_mark_end(&slice[n-1]);
    r->bytes=bytes;r->access=IB_ACCESS_LOCAL_WRITE|access;
    r->mr=ib_alloc_mr(t->pd,IB_MR_TYPE_MEM_REG,bytes/PAGE_SIZE);
    if(IS_ERR(r->mr)){ret=PTR_ERR(r->mr);r->mr=NULL;goto free;}
    ret=ib_map_mr_sg(r->mr,slice,n,&offset,PAGE_SIZE);
    if(ret!=n || r->mr->length!=bytes){ret=ret<0?ret:-EIO;goto free;}
    ib_update_fast_reg_key(r->mr,ib_inc_rkey(r->mr->rkey));
    ep->addr=r->mr->iova;ep->rkey=r->mr->rkey;ep->bytes=bytes;
    ret=0;
free:
    kfree(slice);return ret;
}

/* Five bounded FastReg MRs. The BAR MRs expose exactly one 32-bit doorbell each. */
static int prepare_mr(struct kt_target *t,unsigned int i,void *cpu,dma_addr_t phys,
                      size_t bytes,int access,bool mmio,struct mflashkv_region *ep)
{
    struct kt_mr *r=&t->regions[i];
    struct scatterlist sg;
    unsigned int offset=0;
    int ret;
    r->bytes=bytes;r->mmio=mmio;r->access=IB_ACCESS_LOCAL_WRITE|access;
    if(mmio)r->dma=dma_map_resource(t->ibdev->dma_device,phys,bytes,DMA_BIDIRECTIONAL,DMA_ATTR_SKIP_CPU_SYNC);
    else r->dma=ib_dma_map_single(t->ibdev,cpu,bytes,DMA_BIDIRECTIONAL);
    if(ib_dma_mapping_error(t->ibdev,r->dma))return -EIO;
    r->mapped=true;
    r->mr=ib_alloc_mr(t->pd,IB_MR_TYPE_MEM_REG,DIV_ROUND_UP(bytes+offset_in_page(r->dma),PAGE_SIZE));
    if(IS_ERR(r->mr)){ret=PTR_ERR(r->mr);r->mr=NULL;return ret;}
    sg_init_table(&sg,1);sg_dma_address(&sg)=r->dma;sg_dma_len(&sg)=bytes;
    ret=ib_map_mr_sg(r->mr,&sg,1,&offset,PAGE_SIZE);
    if(ret!=1 || r->mr->length!=bytes)return ret<0?ret:-EIO;
    ib_update_fast_reg_key(r->mr,ib_inc_rkey(r->mr->rkey));
    ep->addr=r->mr->iova;ep->rkey=r->mr->rkey;ep->bytes=bytes;
    return 0;
}
/* The DRAM payload pool as one FastReg MR over its chunks: the peer addresses
 * slot i at data.addr + i * 4096 across chunk boundaries. */
static int prepare_data_mr(struct kt_target *t,struct mflashkv_region *ep)
{
    struct kt_mr *r=&t->regions[2];
    struct scatterlist sg[KT_DATA_CHUNKS];
    unsigned int offset=0,i;
    int ret;
    sg_init_table(sg,t->data_chunks);
    for(i=0;i<t->data_chunks;i++) {
        const size_t bytes=chunk_bytes(t,i);
        t->data_nic[i]=ib_dma_map_single(t->ibdev,t->data[i],bytes,DMA_BIDIRECTIONAL);
        if(ib_dma_mapping_error(t->ibdev,t->data_nic[i]))return -EIO;
        t->data_nic_mapped++;
        sg_dma_address(&sg[i])=t->data_nic[i];sg_dma_len(&sg[i])=bytes;
    }
    r->bytes=t->pool_bytes;r->mmio=false;
    r->access=IB_ACCESS_LOCAL_WRITE|IB_ACCESS_REMOTE_READ|IB_ACCESS_REMOTE_WRITE;
    r->mr=ib_alloc_mr(t->pd,IB_MR_TYPE_MEM_REG,t->pool_bytes/PAGE_SIZE);
    if(IS_ERR(r->mr)){ret=PTR_ERR(r->mr);r->mr=NULL;return ret;}
    ret=ib_map_mr_sg(r->mr,sg,t->data_chunks,&offset,PAGE_SIZE);
    if(ret!=t->data_chunks || r->mr->length!=t->pool_bytes)return ret<0?ret:-EIO;
    ib_update_fast_reg_key(r->mr,ib_inc_rkey(r->mr->rkey));
    ep->addr=r->mr->iova;ep->rkey=r->mr->rkey;ep->bytes=t->pool_bytes;
    return 0;
}
static void qp_event(struct ib_event *event,void *context)
{
    struct kt_target *t=context;
    switch(event->event) {
    case IB_EVENT_QP_FATAL:
    case IB_EVENT_QP_REQ_ERR:
    case IB_EVENT_QP_ACCESS_ERR:
        atomic_set(&t->faulted,1);
        break;
    default:
        break;
    }
    pr_warn("mflashkv_target: QID=%u QP asynchronous event %u\n",t->ep.qid,event->event);
}
/* Called under target_lock, never from the asynchronous callback. Querying the
 * provider also covers hardware errors whose event has not yet been delivered. */
static u32 target_state(struct kt_target *t)
{
    struct ib_qp_attr a={};
    struct ib_qp_init_attr init={};
    lockdep_assert_held(&target_lock);
    if(t->qp && (t->state==MFLASHKV_PREPARED || t->state==MFLASHKV_CONNECTED)) {
        if(ib_query_qp(t->qp,&a,IB_QP_STATE,&init) ||
           a.qp_state!=(t->state==MFLASHKV_CONNECTED?IB_QPS_RTS:IB_QPS_INIT))
            atomic_set(&t->faulted,1);
    }
    return atomic_read(&t->faulted)?MFLASHKV_FAULTED:t->state;
}
static int transport_prepare(struct kt_target *t,const char *target_hca)
{
    struct ib_qp_init_attr init={};
    struct ib_qp_attr attr={};
    struct ib_port_attr port_attr;
    union ib_gid gid;
    int ret;
    if(hbm && !t->hbm_buffer)return -ENODATA;
    t->ibdev=ib_device_get_by_name(target_hca,RDMA_DRIVER_MLX5);
    if(!t->ibdev)return -ENODEV;
    if(!dev_is_pci(t->ibdev->dma_device))return -EXDEV;
    ret=ib_query_port(t->ibdev,port,&port_attr);if(ret)return ret;
    t->ep.path_mtu=ib_mtu_enum_to_int(port_attr.active_mtu);
    if(path_mtu)t->ep.path_mtu=min(t->ep.path_mtu,path_mtu);
    ret=rdma_query_gid(t->ibdev,port,gid_index,&gid);if(ret)return ret;
    memcpy(t->ep.gid,gid.raw,16);
    t->pd=ib_alloc_pd(t->ibdev,0);
    if(IS_ERR(t->pd)){ret=PTR_ERR(t->pd);t->pd=NULL;return ret;}
    t->cq=ib_alloc_cq(t->ibdev,t,32,0,IB_POLL_DIRECT);
    if(IS_ERR(t->cq)){ret=PTR_ERR(t->cq);t->cq=NULL;return ret;}
    init.send_cq=init.recv_cq=t->cq;init.qp_type=IB_QPT_RC;
    init.cap.max_send_wr=16;init.cap.max_recv_wr=1;init.cap.max_send_sge=1;init.cap.max_recv_sge=1;
    init.sq_sig_type=IB_SIGNAL_REQ_WR;init.event_handler=qp_event;init.qp_context=t;
    t->qp=ib_create_qp(t->pd,&init);
    if(IS_ERR(t->qp)){ret=PTR_ERR(t->qp);t->qp=NULL;return ret;}
    attr.qp_state=IB_QPS_INIT;attr.port_num=port;attr.qp_access_flags=IB_ACCESS_REMOTE_READ|IB_ACCESS_REMOTE_WRITE;
    ret=ib_modify_qp(t->qp,&attr,IB_QP_STATE|IB_QP_PKEY_INDEX|IB_QP_PORT|IB_QP_ACCESS_FLAGS);if(ret)return ret;
    t->ep.qpn=t->qp->qp_num;
    if(!t->ep.qpn || t->ep.qpn>0xffffff)return -EPROTO;
    if(hbm) {
        ret=hbm_map(t->hbm_buffer,t->ibdev->dma_device,&t->hbm_nic);if(ret)return ret;
        ret=prepare_hbm_mr(t,0,0,MFLASHKV_SQ_BYTES,IB_ACCESS_REMOTE_WRITE|IB_ACCESS_REMOTE_READ,&t->ep.sq);if(ret)return ret;
        ret=prepare_hbm_mr(t,1,MFLASHKV_SQ_BYTES,MFLASHKV_CQ_BYTES,IB_ACCESS_REMOTE_READ,&t->ep.cq);if(ret)return ret;
        ret=prepare_hbm_mr(t,2,MFLASHKV_QUEUE_BYTES,MFLASHKV_DATA_BYTES,IB_ACCESS_REMOTE_READ|IB_ACCESS_REMOTE_WRITE,&t->ep.data);
    }else {
        const size_t sq_bytes=(size_t)t->ep.depth*64;
        ret=prepare_mr(t,0,t->queues,0,sq_bytes,IB_ACCESS_REMOTE_WRITE|IB_ACCESS_REMOTE_READ,false,&t->ep.sq);if(ret)return ret;
        ret=prepare_mr(t,1,t->queues+sq_bytes,0,(size_t)t->ep.depth*16,IB_ACCESS_REMOTE_READ,false,&t->ep.cq);if(ret)return ret;
        ret=prepare_data_mr(t,&t->ep.data);
    }
    if(ret)return ret;
    ret=prepare_mr(t,3,NULL,pci_resource_start(t->ssd,0)+NVME_REG_DBS+(2*t->ep.qid)*t->ep.db_stride,4,IB_ACCESS_REMOTE_WRITE,true,&t->ep.sqdb);if(ret)return ret;
    ret=prepare_mr(t,4,NULL,pci_resource_start(t->ssd,0)+NVME_REG_DBS+(2*t->ep.qid+1)*t->ep.db_stride,4,IB_ACCESS_REMOTE_WRITE,true,&t->ep.cqdb);if(ret)return ret;
    t->state=MFLASHKV_PREPARED;
    return target_state(t)==MFLASHKV_PREPARED?0:-EIO;
}
struct kt_resolve {
    struct completion done;
    int status;
};
static void resolve_done(int status,struct sockaddr *src,
                         struct rdma_dev_addr *addr,void *context)
{
    struct kt_resolve *r=context;
    r->status=status;complete(&r->done);
}
/* Kernel QPs require an explicitly resolved Ethernet next hop, including VRF routes. */
static int resolve_peer(struct kt_target *t,const union ib_gid *peer,struct rdma_ah_attr *ah)
{
    struct sockaddr_storage src={},dst={};
    struct rdma_dev_addr addr={.net=&init_net};
    struct kt_resolve r;
    const struct ib_gid_attr *sgid;
    int ret;
    sgid=rdma_get_gid_attr(t->ibdev,port,gid_index);
    if(IS_ERR(sgid))return PTR_ERR(sgid);
    if(sgid->gid_type!=IB_GID_TYPE_ROCE_UDP_ENCAP ||
       memcmp(sgid->gid.raw,t->ep.gid,16)){ret=-EADDRNOTAVAIL;goto out;}
    addr.sgid_attr=sgid;
    rdma_gid2ip((struct sockaddr *)&src,&sgid->gid);
    rdma_gid2ip((struct sockaddr *)&dst,peer);
    init_completion(&r.done);r.status=-ETIMEDOUT;
    ret=rdma_resolve_ip((struct sockaddr *)&src,(struct sockaddr *)&dst,
                        &addr,3000,resolve_done,true,&r);
    if(ret)goto out;
    if(wait_for_completion_timeout(&r.done,msecs_to_jiffies(5000)))ret=r.status;
    else ret=-ETIMEDOUT;
    /* Synchronize the callback before its stack storage or GID reference is released. */
    rdma_addr_cancel(&addr);
    if(!ret) {
        if(!is_valid_ether_addr(addr.dst_dev_addr)){ret=-EHOSTUNREACH;goto out;}
        memcpy(ah->roce.dmac,addr.dst_dev_addr,ETH_ALEN);
        ah->grh.hop_limit=addr.hoplimit;
        pr_info("mflashkv_target: RoCE next hop %pM, hop limit %u\n",ah->roce.dmac,ah->grh.hop_limit);
    }
out:
    rdma_put_gid_attr(sgid);return ret;
}
static int transport_connect(struct kt_target *t,const struct mflashkv_endpoint *peer)
{
    struct ib_qp_attr a={};
    union ib_gid gid;
    struct ib_wc wc;
    const struct ib_send_wr *bad;
    int ret,n,i;
    if(target_state(t)!=MFLASHKV_PREPARED)return -EIO;
    if(peer->abi!=MFLASHKV_ABI || peer->qid!=t->ep.qid || !peer->qpn || peer->qpn>0xffffff)return -EINVAL;
    if(!mflashkv_valid_path_mtu(peer->path_mtu) || peer->path_mtu>t->ep.path_mtu)return -EINVAL;
    memcpy(gid.raw,peer->gid,16);
    a.qp_state=IB_QPS_RTR;a.path_mtu=ib_mtu_int_to_enum(peer->path_mtu);a.dest_qp_num=peer->qpn;
    a.max_dest_rd_atomic=rd_atomic<1?1:rd_atomic>16?16:rd_atomic;a.min_rnr_timer=12;
    a.ah_attr.type=RDMA_AH_ATTR_TYPE_ROCE;a.ah_attr.port_num=port;
    rdma_ah_set_grh(&a.ah_attr,&gid,0,gid_index,64,traffic_class);
    ret=resolve_peer(t,&gid,&a.ah_attr);if(ret)goto fail;
    ret=ib_modify_qp(t->qp,&a,IB_QP_STATE|IB_QP_AV|IB_QP_PATH_MTU|IB_QP_DEST_QPN|
        IB_QP_RQ_PSN|IB_QP_MAX_DEST_RD_ATOMIC|IB_QP_MIN_RNR_TIMER);
    if(ret)goto fail;
    memset(&a,0,sizeof(a));a.qp_state=IB_QPS_RTS;a.timeout=14;a.retry_cnt=3;a.rnr_retry=3;a.max_rd_atomic=rd_atomic<1?1:rd_atomic>16?16:rd_atomic;
    ret=ib_modify_qp(t->qp,&a,IB_QP_STATE|IB_QP_SQ_PSN|IB_QP_TIMEOUT|IB_QP_RETRY_CNT|
        IB_QP_RNR_RETRY|IB_QP_MAX_QP_RD_ATOMIC);
    if(ret)goto fail;
    for(i=0;i<5;i++) {
        struct ib_reg_wr wr={};
        unsigned long end=jiffies+msecs_to_jiffies(5000);
        wr.wr.wr_id=i+1;wr.wr.opcode=IB_WR_REG_MR;wr.wr.send_flags=IB_SEND_SIGNALED;
        wr.mr=t->regions[i].mr;wr.key=wr.mr->rkey;wr.access=t->regions[i].access;
        ret=ib_post_send(t->qp,&wr.wr,&bad);if(ret)goto fail;t->setup_wrs++;
        do {
            n=ib_poll_cq(t->cq,1,&wc);
            if(n<0){ret=n;goto fail;}
            if(n)break;
            if(time_after(jiffies,end)){ret=-ETIMEDOUT;goto fail;}
            usleep_range(50,100);
        } while(1);
        if(wc.status || wc.wr_id!=i+1){pr_err("mflashkv_target: REG_MR %d wc=%u vendor=%x\n",i,wc.status,wc.vendor_err);ret=-EIO;goto fail;}
        t->registered++;
    }
    t->state=MFLASHKV_CONNECTED;
    if(target_state(t)!=MFLASHKV_CONNECTED){ret=-EIO;goto fail;}
    pr_info("mflashkv_target: %s QP=%u connected, 5 bounded MRs active; no request polling worker\n",pci_name(t->ssd),t->ep.qpn);
    return 0;
fail:
    t->state=MFLASHKV_FAULTED;atomic_set(&t->faulted,1);return ret;
}

/* Stop every RDMA accessor before stopping SSD DMA or freeing any group. */
static int transport_stop(struct kt_target *t)
{
    int ret,i;
    t->state=MFLASHKV_FAULTED;
    if(t->qp){ret=ib_destroy_qp(t->qp);if(ret)return ret;t->qp=NULL;}
    for(i=0;i<5;i++) {
        struct kt_mr *r=&t->regions[i];
        if(r->mr){ret=ib_dereg_mr(r->mr);if(ret)return ret;r->mr=NULL;}
        if(r->mapped) {
            if(r->mmio)dma_unmap_resource(t->ibdev->dma_device,r->dma,r->bytes,DMA_BIDIRECTIONAL,DMA_ATTR_SKIP_CPU_SYNC);
            else ib_dma_unmap_single(t->ibdev,r->dma,r->bytes,DMA_BIDIRECTIONAL);
            r->mapped=false;
        }
    }
    for(i=0;i<(int)t->data_nic_mapped;i++)
        ib_dma_unmap_single(t->ibdev,t->data_nic[i],chunk_bytes(t,i),DMA_BIDIRECTIONAL);
    t->data_nic_mapped=0;
    if(t->hbm_buffer)hbm_unmap(t->hbm_buffer,&t->hbm_nic);
    if(t->cq){ib_free_cq(t->cq);t->cq=NULL;}
    if(t->pd){ib_dealloc_pd(t->pd);t->pd=NULL;}
    if(t->ibdev){ib_device_put(t->ibdev);t->ibdev=NULL;}
    return 0;
}
