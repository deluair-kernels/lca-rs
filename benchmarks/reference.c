#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#define N 592
static int x[N][3];
static double init[N][2], r[N][2];
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9*t.tv_nsec;
}
static double fit(void) {
    double ll=0;
    memcpy(r,init,sizeof r);
    for(int it=0;it<30;it++) {
        double m[2]={0}, p[10][2]={{0}};
        for(int i=0;i<N;i++) for(int h=0;h<2;h++) {
            m[h]+=r[i][h];
            for(int j=0;j<3;j++) p[x[i][j]][h]+=r[i][h];
        }
        for(int j=0;j<10;j++) for(int h=0;h<2;h++) p[j][h]*=1./m[h];
        ll=0;
        for(int i=0;i<N;i++) {
            for(int h=0;h<2;h++)
                r[i][h]=m[h]/N*p[x[i][0]][h]*p[x[i][1]][h]*p[x[i][2]][h];
            double z=r[i][0]+r[i][1];
            ll+=log(z);
            for(int h=0;h<2;h++) r[i][h]*=1./z;
        }
    }
    return ll;
}
int main(void) {
    int n=0;
    for(int j=0;j<32;j++) {
        int count;
        if(scanf("%d",&count)!=1 || count<0 || count>N-n) return 1;
        while(count--) {
            x[n][0]=j%4; x[n][1]=4+j/4%4; x[n][2]=8+j/16;
            init[n][0]=(2+j%4+j/4%4+j/16)/12.;
            init[n][1]=1-init[n][0];
            n++;
        }
    }
    if(n!=N) return 1;
    for(int i=0;i<10;i++) {
        double start=now(), ll=fit(), elapsed=now()-start, moment=0;
        for(int j=0;j<N;j++) moment+=(j+1)*r[j][0];
        if(i) printf("%.17g %.17g %.17g\n",elapsed,ll,moment);
    }
}
