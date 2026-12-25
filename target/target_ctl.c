#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include "mflashkv/urma_uapi.h"
static void fail(const char *what){perror(what);exit(1);}
static unsigned int parse_id(const char *text,unsigned int first,unsigned int last)
{
    char *end;
    unsigned long value=strtoul(text,&end,0);
    if(!isdigit((unsigned char)text[0]) || *end || value<first || value>last) {
        fprintf(stderr,"Invalid ID '%s' (expected %u..%u)\n",text,first,last);
        exit(2);
    }
    return (unsigned int)value;
}
static int write_endpoint(int fd, const void *endpoint, size_t size)
{
    const unsigned char *data = endpoint;
    while (size) {
        ssize_t n = write(fd, data, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return n < 0 ? errno : EIO;
        data += n;
        size -= n;
    }
    return 0;
}

static void target_ioctl(unsigned cmd, void *request, const char *path,
                         const void *endpoint, size_t size)
{
    int fd = open("/dev/mflashkv_target", O_RDWR | O_CLOEXEC);
    if (fd < 0) fail("open target");
    int output = -1;
    if (path) {
        /* Each exported capability gets a new private file before PREPARE. */
        output = open(path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
        if (output < 0) fail("create endpoint");
    }
    int error = 0;
    const char *action = "target ioctl";
    if (ioctl(fd, cmd, request) < 0) {
        error = errno;
    } else if (output >= 0) {
        action = cmd == MFLASHKV_URMA_PREPARE ? "write endpoint (stop target before retry)" : "write endpoint";
        error = write_endpoint(output, endpoint, size);
    }
    if (output >= 0 && close(output) < 0 && !error)
        error = errno;
    close(fd);
    if (error) {
        if (path) unlink(path);
        errno = error;
        fail(action);
    }
}

static int prepare_urma(unsigned int index, unsigned int qid, const char *path)
{
    struct mflashkv_urma_request request = {.index = index, .qid = qid};
    target_ioctl(MFLASHKV_URMA_PREPARE, &request, path, &request.endpoint, sizeof(request.endpoint));
    printf("index=%u qid=%u depth=%u registered_segments=%u\n",
           index, qid, request.endpoint.nvme.depth, request.registered_segments);
    return 0;
}
int main(int argc,char **argv)
{
    struct mflashkv_request r={};unsigned cmd;
    if(argc<3){fprintf(stderr,"target_ctl stop INDEX | query|prepare|connect INDEX QID [metadata.bin] | prepare-urma INDEX QID ENDPOINT\n");return 2;}
    r.index=parse_id(argv[2],0,MFLASHKV_MAX_TARGETS-1);
    if(!strcmp(argv[1],"stop"))cmd=MFLASHKV_STOP;
    else {
        if(argc<4)return 2;
        r.qid=parse_id(argv[3],1,MFLASHKV_QPS);
        if(!strcmp(argv[1],"prepare-urma")) {
            if(argc!=5)return 2;
            return prepare_urma(r.index,r.qid,argv[4]);
        }
        if(!strcmp(argv[1],"query"))cmd=MFLASHKV_QUERY;
        else if(!strcmp(argv[1],"prepare"))cmd=MFLASHKV_PREPARE;
        else if(!strcmp(argv[1],"connect"))cmd=MFLASHKV_CONNECT;
        else return 2;
    }
    if ((cmd == MFLASHKV_QUERY || cmd == MFLASHKV_PREPARE) && argc > 5) return 2;
    if(cmd==MFLASHKV_CONNECT){
        if(argc!=5)return 2;
        FILE *f=fopen(argv[4],"rb");if(!f)fail("peer file");
        if(fread(&r.endpoint,sizeof(r.endpoint),1,f)!=1 || fgetc(f)!=EOF)fail("peer size");
        fclose(f);
    }
    const char *path = (cmd == MFLASHKV_QUERY || cmd == MFLASHKV_PREPARE) && argc == 5 ? argv[4] : NULL;
    target_ioctl(cmd, &r, path, &r.endpoint, sizeof(r.endpoint));
    printf("pid=%d index=%u qid=%u state=%u qpn=%u created_qps=%u initialized_qps=%u depth=%u buffer_slots=%u registered_mrs=%u setup_wrs=%u buffer=%s endpoint_bytes=%zu fd=CLOSED\n",
        getpid(),r.index,r.qid,r.state,r.endpoint.qpn,r.created_qps,r.initialized_qps,r.endpoint.depth,r.endpoint.buffer_slots,r.registered_mrs,r.setup_wrs,
        r.endpoint.buffer_kind==MFLASHKV_BUFFER_HBM?"hbm":"dram",sizeof(r.endpoint));
    return 0;
}
