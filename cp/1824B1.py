import sys
#from collections import defaultdict, deque, Counter
import heapq
import math

# Overwrite standard input for fast I/O
input = sys.stdin.readline

# Increase recursion depth for deep trees/graphs (Codeforces default is often too low)
#sys.setrecursionlimit(200000)

def solve():
    """
    Main logic for a single test case.
    """
    # 1. Read a single integer
    # n = int(input())
    
    # 2. Read multiple integers on a single line

                        
    # 3. Read a list of integers
    # a = list(map(int, input().split()))
    
    # 4. Read a string (strip to remove the trailing newline character '\n')
    # s = input().strip()
    
    pass

if __name__ == '__main__':
    # Most Codeforces problems have multiple test cases.
    # If a problem only has one test case, remove the loop and just call solve() once.
    n,k = map(int, input().split())
    adj=[[] for _ in range(n)]
    for _ in range(n-1):
        u,v = map(int, input().split())
        adj[u-1].append(v-1)
        adj[v-1].append(u-1)
    if k&1==1:
        print(1)
    else:
        ev=0
        par=[0]*n
        hs=[0]*n
        q=[0]
        hs[0]=1
        par[0]=-1
        od=1
        while q:
            v=q.pop()
            for u in adj[v]:
                if par[u]==0:
                    q.append(u)
                    par[u]=v
                    hs[u]=hs[v]+1
                    if hs[u]&1==1:
                        od+=1
                    else:
                        ev+=1
        MOD=pow(10,9)+7
        p=ev*od+MOD
        print((p*pow(n*(n-1)//2,-1,MOD))%MOD)


#Subroutine for creating a list of all primes up to n
#Sieve approach, removes all multiples, runtime O(n log log n)
def all_divs_up_to(n):
    ls=[-1]*n
    for i in range(2,n):
        if ls[i]==-1:
            for j in range(i*i,n,i):
                if ls[j]==-1:
                    ls[j]=i
    ls[0]=0
    ls[1]=1
    primes=[j for j in range(n) if ls[j]==-1]
    return ls

def factorial_list(n, MOD):
    factorial = [1]
    for i in range(1,n+1):
        factorial.append(factorial[-1] * i % MOD)
    return factorial

def factorial_val(n, MOD):
    factorial = 1
    for i in range(1,n+1):
        factorial = (factorial*i)% MOD
    return factorial
    
def choose(n, k, MOD):
    num = factorial_val(n)
    denom = factorial_val(k) * factorial_val(n-k) % MOD
    return (num * pow(denom, -1, MOD)) % MOD

def dijkstra(n,start,edges):
    MAX = pow(10,18)
    dist = [MAX]*n
    adj=[[] for _ in range(n)]
    for (u,v,w) in edges:
        adj[u-1].append((v-1,w))
        adj[v-1].append((u-1,w))
    q=[(0,start-1)]
    heapq.heapify(q)
    fin=[0]*n
    while q:
        (d,v)=heapq.heappop(q)
        if fin[v]==0:
            fin[v]=1
            dist[v]=d
            for (u,w) in adj[v]:
                if fin[u]==0:
                    heapq.heappush(q,(d+w,u))
    return dist

def mat_mul(X,Y,MOD):
    m=len(X)
    n=len(X[0])
    p=len(Y[0])
    Z=[]
    for i in range(m):
        row=[]
        for j in range(p):
            val=0
            for k in range(n):
                val+=(X[i][k]*Y[k][j])
                val=val%MOD
            row.append(val)
        Z.append(row)
    return(Z)

def mat_pow(M,e,MOD):
    m=len(M)
    R=[]
    for i in range(m):
        out=[0]*m
        out[i]=1
        R.append(out)
    C=M
    p=1
    while p<=e.bit_length():
        if (e>>(p-1))&1==1:
            R=mat_mul(R,C,MOD)
        C=mat_mul(C,C,MOD)
        p+=1
    return R
