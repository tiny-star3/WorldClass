# Lab 5: Sharded Key/Value Service

**实验原址**：[6.5840 Lab 5: Sharded Key/Value Service](https://pdos.csail.mit.edu/6.824/labs/lab-shard1.html)  
非常感谢老师的付出和开源，以下是作业介绍和我的实现(特别感谢 Google AI Studio 和 Gemini，VS Code+Claude Code+Deepseek 提供远程指导😝)  

<img src="Lab5 Sharded KeyValue Service/shardkv.png" alt="shardkv design" style="zoom: 67%;" />
https://pdos.csail.mit.edu/6.824/labs/shardkv.png

## Part A: Moving shards

### 通过测试代码

```go

```

```go

```

```go

```

```go

```

```go

```

```bash
$ make RUN="-run TestInitQuery5A" shardkv
go build -race -o main/kvsrv1d main/kvsrv1d.go
go build -race -o main/shardgrp1d main/shardgrp1d.go
cd shardkv1; go test -timeout 15m -v -race -run TestInitQuery5A
=== RUN   TestInitQuery5A
Test (5A): Init and Query ... (reliable network)...
  ... Passed --  time  0.0s #peers 1 #RPCs     2 #Ops    0
--- PASS: TestInitQuery5A (0.12s)
PASS
ok      6.5840/shardkv1 1.132s
```

```bash
$ make RUN="-run TestStaticOneShardGroup5A" shardkv
go build -race -o main/kvsrv1d main/kvsrv1d.go
go build -race -o main/shardgrp1d main/shardgrp1d.go
cd shardkv1; go test -timeout 15m -v -race -run TestStaticOneShardGroup5A
=== RUN   TestStaticOneShardGroup5A
Test (5A): one shard group ... (reliable network)...
  ... Passed --  time  3.7s #peers 1 #RPCs  1166 #Ops  420
--- PASS: TestStaticOneShardGroup5A (3.86s)
PASS
ok      6.5840/shardkv1 4.879s
```

### 错误分析

**① non-constant format string in call to (*6.5840/tester1.Config).Fatalf**  
	Go 语言的编译错误，通常出现在较新版本的 Go 编译器中（或者开启了严格的 printf 检查）  
	报错 non-constant format string in call to ... Fatalf 是因为代码在调用 Fatalf 函数时，第一个参数不是一个常量字符串（即直接传入了一个变量），而 Go 编译器要求 Printf 风格的函数第一个参数必须是字面量格式字符串

```bash
$ make RUN="-run TestInitQuery5A" shardkv
go build -race -o main/kvsrv1d main/kvsrv1d.go
go build -race -o main/shardgrp1d main/shardgrp1d.go
cd shardkv1; go test -timeout 15m -v -race -run TestInitQuery5A
# 6.5840/shardkv1
# [6.5840/shardkv1]
./test.go:218:15: non-constant format string in call to (*6.5840/tester1.Config).Fatalf
FAIL    6.5840/shardkv1 [build failed]
make: *** [Makefile:37: shardkv] Error 1
```

**修复方案**  
	修改实验提供的测试代码文件 ./test.go， 定位到第 218 行  

```go
// 将 ts.Fatalf(err) 改为下面
ts.Fatalf("%s", err)
```

**② 重启后 Raft 日志无法回放导致 shard 状态丢失**  
	能够把installshard等操作记录到日志，但是重启服务器后读不到关于shard日志，从而不能恢复服务器负责哪些shard  
	在 server.go 中，`Get` 和 `Put` 的处理逻辑是：  
		检查 kv.shards → 不通过则返回 ErrWrongGroup → 通过才调用 rsm.Submit  
	重启后如果没有 snapshot（或者 snapshot 尚未被 RSM Reader 处理），`kv.shards` 是空的。此时 Get/Put 进来 → shard 检查失败 → 直接返回 `ErrWrongGroup` → `rsm.Submit` 不会被调用 → Raft 不会追加新日志 → `commitIndex` 不会推进 → `serverTask` 永远无法回放旧的 InstallShard 日志 → `kv.shards` 永远为空  
	这是一个循环依赖：  
		kv.shards 为空 → Get/Put 返回 ErrWrongGroup → 不调用 rsm.Submit → commitIndex 不推进 → 旧日志不回放 → kv.shards 保持为空

```go
func (kv *KVServer) Get(args *rpc.GetArgs, reply *rpc.GetReply) {
	// Your code here
	// log.Printf("gid %v server %v args %v", kv.gid, kv.me, args)
	kv.mu.Lock()
	shard := shardcfg.Key2Shard(args.Key)
	v, ok := kv.shards[shard]
	if ok == false || v == false {
		log.Printf("gid %v server %v shard %v ok %v v %v", kv.gid, kv.me, shard, ok, v)
		kv.mu.Unlock()
		reply.Err = rpc.ErrWrongGroup
		return
	}
	kv.mu.Unlock()
	err, rep := kv.rsm.Submit(*args)
	if err != rpc.OK {
		reply.Err = err
		return
	}
	t, ok := rep.(rpc.GetReply)
	if !ok {
		log.Printf("Get rep.(rpc.GetReply) type casts error")
		reply.Err = rpc.ErrWrongLeader
		return
	}
	reply.Value = t.Value
	reply.Version = t.Version
	reply.Err = t.Err
}

func (kv *KVServer) Put(args *rpc.PutArgs, reply *rpc.PutReply) {
	// Your code here
	kv.mu.Lock()
	shard := shardcfg.Key2Shard(args.Key)
	v, ok := kv.shards[shard]
	if ok == false || v == false {
		kv.mu.Unlock()
		reply.Err = rpc.ErrWrongGroup
		return
	}
	kv.mu.Unlock()
	err, rep := kv.rsm.Submit(*args)
	if err != rpc.OK {
		reply.Err = err
		return
	}
	t, ok := rep.(rpc.PutReply)
	if !ok {
		log.Printf("Put rep.(rpc.PutReply) type casts error")
		reply.Err = rpc.ErrWrongLeader
		return
	}
	reply.Err = t.Err
}
```

​	根本原因：Raft 节点当选 Leader 后，没有提交一条 no-op 空日志来推进 `commitIndex`。标准 Raft 要求 Leader 上任后立即提交一条当前任期的 no-op 条目，从而让 `commitIndex` 越过所有旧任期已提交的日志，触发状态机回放。你的实现中没有这个机制，所以只能靠客户端请求来推进 commitIndex，但 shard 检查又挡住了客户端请求  
​	具体来说，看 raft.go：  

```go
// the service or tester wants to create a Raft server. the ports
// of all the Raft servers (including this one) are in peers[]. this
// server's port is peers[me]. all the servers' peers[] arrays
// have the same order. persister is a place for this server to
// save its persistent state, and also initially holds the most
// recent saved state, if any. applyCh is a channel on which the
// tester or service expects Raft to send ApplyMsg messages.
// Make() must return quickly, so it should start goroutines
// for any long-running work.
func Make(peers []*labrpc.ClientEnd, me int,
	persister *tester.Persister, applyCh chan raftapi.ApplyMsg) raftapi.Raft {
	rf := &Raft{}
	rf.peers = peers
	rf.persister = persister
	rf.me = me

	// Your initialization code here (3A, 3B, 3C).
	rf.applyCond = sync.NewCond(&rf.mu)
	rf.applyCh = applyCh
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	rf.state = 2
	rf.lastHeartbeat = time.Now()
	// The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
	rf.log = append(rf.log, LogEntry{
		Term: 0,
	})
	rf.X = 0

	// 读取 snapShot 并应用
	// 先读取 snapshot 再读取 log, 因为 log 中包含 shard 操作
	rf.snapShot = persister.ReadSnapshot()
	if len(rf.snapShot)>0{
		// 构造一个特殊的 ApplyMsg
		msg := raftapi.ApplyMsg{
			SnapshotValid: true,                  // 告诉测试框架：这是一个快照，不是普通日志
			Snapshot:      rf.snapShot,             // 这里的 Data 是 Leader 发来的快照原始字节
			SnapshotIndex: rf.X, // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
			SnapshotTerm:  rf.log[0].Term,
		}
		DPrintf("server %d read snapshot", rf.me)
		go func() {
			rf.applyCh<-msg
		}()
		DPrintf("server %d read snapshot", rf.me)
	}

	// DPrintf("server %d readPersist", rf.me)
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())
	log.Printf("server %d restart", me)
	for i := range rf.log{
		log.Printf("server %v log %v idx %v", me, rf.log[i], i)
	}
	log.Printf("X %v", rf.X)
	// DPrintf("server %d readPersist finihed", rf.me)

	// 根据恢复后的日志长度初始化 nextIndex
	// 统一初始化所有 server nextIndex 和 matchIndex, 当选 Leader 时只需更新值
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log) + rf.X
		// 当前匹配的项为0, 不能从 rf.X 开始, 否则导致 InstallSnap 时更新错误
		rf.matchIndex[i] = 0
	}
	rf.commitIndex = rf.X
	rf.lastApplied = rf.X

	// start ticker goroutine to start elections
	go rf.ticker()

	// 所有服务器开启 leaderTask 和 serverTask
	go rf.leaderTask()
	go rf.serverTask()

	return rf
}
```

​	重启后 `commitIndex = X`，但日志中实际有大量已提交的条目在 X 之后（包括 InstallShard）。这些旧条目的 term 不等于 `currentTerm`，不满足 raft.go 的提交条件：  

```go
// If there exists an N such that N > commitIndex, a majority ofmatchIndex[i] ≥ N, and log[N].term == currentTerm: set commitIndex = N
// 更新 commitIndex, 找到 replicate log 中的 Follower(matchIndex) 中的大多数
// Leader 在计算法定人数（Quorum）时，只对自己 当前任期 的日志进行计数
// Leader 只能提交自己 Term 内的 log, 从而被动提交 Term 内的 log
for i := len(rf.log) + rf.X - 1; i > rf.commitIndex; i-- {
    count := 0
    for j := range rf.peers {
        if rf.matchIndex[j] >= i {
            count++
        }
    }
    if count > len(rf.peers)/2 && rf.log[i-rf.X].Term == rf.currentTerm {
        rf.commitIndex = i
        // 唤醒 serverTask, 应用 log
        rf.applyCond.Broadcast()
        DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
        break
    }
}
```

​	所以除非有一条当前任期的条目被提交，否则 commitIndex 永远卡在 X，旧日志永远不会被回放  

**修复方案**  
	shardgrp/server.go Leader 当选后立即提交一条 no-op 条目（标准 Raft 做法），这样 commitIndex 会推进并触发旧日志回放，shard 状态自然恢复  
	Leader 当选 → 提交 `NoOpArgs`（当前任期）→ 该 entry 被多数派复制 → commitIndex 推进 → 路径中所有已提交但未应用的旧 entry（InstallShard 等）被回放 → `kv.shards` 恢复正确 → Get/Put 正常服务  

```go
package shardgrp

import (
	"bytes"
	"log"
	"sync"
	"time"

	"6.5840/kvraft1/rsm"
	"6.5840/kvsrv1/rpc"
	"6.5840/labgob"
	"6.5840/labrpc"
	"6.5840/shardkv1/shardcfg"
	"6.5840/shardkv1/shardgrp/shardrpc"
	tester "6.5840/tester1"
)

const (
	ENVKEY = "65840ENV"
)

// NoOpArgs is submitted after leader election to trigger Raft log replay.
type NoOpArgs struct{}

type Value struct {
	Value   string
	Version rpc.Tversion
}

type Shard struct{
	KvMap     map[string]Value
	IsFreeze  bool	// true 表示 freeze
}

type KVServer struct {
	me  int
	rsm *rsm.RSM
	gid tester.Tgid

	// Your code here
	mu        sync.Mutex
	configNum shardcfg.Tnum
	shards    map[shardcfg.Tshid]*Shard 
}

func (kv *KVServer) DoOp(req any) any {
	// Your code here
	kv.mu.Lock()
	defer kv.mu.Unlock()
	// if kv.gid == tester.Tgid(1){
	// 	log.Printf("gid %v server %v req %v", kv.gid, kv.me, req)
	// }
	switch v := req.(type) {
	case rpc.GetArgs:
		var rep rpc.GetReply
		val, ok := kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key]
		if ok {
			rep.Value = val.Value
			rep.Version = val.Version
			rep.Err = rpc.OK
		} else {
			rep.Err = rpc.ErrNoKey
		}
		return rep
	case rpc.PutArgs:
		var rep rpc.PutReply
		val, ok := kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key]
		if ok {
			if val.Version == v.Version {
				kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, v.Version + 1}
				rep.Err = rpc.OK
			} else {
				rep.Err = rpc.ErrVersion
			}
		} else {
			if v.Version == 0 {
				kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, 1}
				rep.Err = rpc.OK
			} else {
				rep.Err = rpc.ErrVersion
			}
		}
		return rep
	case shardrpc.FreezeShardArgs:
		var rep shardrpc.FreezeShardReply
		w := new(bytes.Buffer)
		e := labgob.NewEncoder(w)
		kv.shards[v.Shard].IsFreeze = true
		e.Encode(kv.shards[v.Shard].KvMap)
		rep.State = w.Bytes()
		rep.Err = rpc.OK
		rep.Num = v.Num
		kv.configNum = v.Num
		return rep
	case shardrpc.InstallShardArgs:
		var rep shardrpc.InstallShardReply
		kv.configNum = v.Num
		// 当 v.State 为 nil 时, 也要记录 shard
		kv.shards[v.Shard] = &Shard{
			IsFreeze: false,
		}
		if len(v.State) > 0 {
			r := bytes.NewBuffer(v.State)
			d := labgob.NewDecoder(r)
			var kvMap map[string]Value
			if d.Decode(&kvMap) != nil {
				log.Printf("server %d InstallShard: decode error!", kv.me)
			} else {
				kv.shards[v.Shard].KvMap = kvMap
			}
		}else{
			kv.shards[v.Shard].KvMap = make(map[string]Value)
		}
		// log.Printf("gid %v server %v install shard %v", kv.gid, kv.me, v.Shard)
		rep.Err = rpc.OK
		return rep
	case shardrpc.DeleteShardArgs:
		var rep shardrpc.DeleteShardReply
		delete(kv.shards, v.Shard)
		rep.Err = rpc.OK
		return rep
	case NoOpArgs:
    	var rep rpc.PutReply
    	rep.Err = rpc.OK
    	return rep
	default:
		log.Printf("server %d DoOp error: unknown type", kv.me)
	}
	return nil
}

func (kv *KVServer) Snapshot() []byte {
	// Your code here
	w := new(bytes.Buffer)
	e := labgob.NewEncoder(w)
	kv.mu.Lock()
	e.Encode(kv.shards)
	e.Encode(kv.configNum)
	kv.mu.Unlock()
	return w.Bytes()
}

func (kv *KVServer) Restore(data []byte) {
	// Your code here
	r := bytes.NewBuffer(data)
	d := labgob.NewDecoder(r)
	var shards map[shardcfg.Tshid]*Shard
	var configNum shardcfg.Tnum
	if d.Decode(&shards) != nil ||
		d.Decode(&configNum) != nil {
		log.Printf("server %d Restore: decode error!", kv.me)
	} else {
		kv.mu.Lock()
		kv.shards = shards
		kv.configNum = configNum
		// log.Printf("gid %v server %v restore", kv.gid, kv.me)
		kv.mu.Unlock()
	}
}

func (kv *KVServer) Get(args *rpc.GetArgs, reply *rpc.GetReply) {
	// Your code here
	// log.Printf("gid %v server %v args %v", kv.gid, kv.me, args)
	kv.mu.Lock()
	shard := shardcfg.Key2Shard(args.Key)
	v, ok := kv.shards[shard]
	// "freeze" the shard at the source shardgrp, causing that shardgrp to reject Put's for keys in the moving shard
	if ok == false || v.IsFreeze == true {
		// log.Printf("gid %v server %v shard %v ok %v v %v", kv.gid, kv.me, shard, ok, v)
		kv.mu.Unlock()
		reply.Err = rpc.ErrWrongGroup
		return
	}
	kv.mu.Unlock()
	err, rep := kv.rsm.Submit(*args)
	if err != rpc.OK {
		reply.Err = err
		return
	}
	t, ok := rep.(rpc.GetReply)
	if !ok {
		log.Printf("Get rep.(rpc.GetReply) type casts error")
		reply.Err = rpc.ErrWrongLeader
		return
	}
	reply.Value = t.Value
	reply.Version = t.Version
	reply.Err = t.Err
}

func (kv *KVServer) Put(args *rpc.PutArgs, reply *rpc.PutReply) {
	// Your code here
	kv.mu.Lock()
	shard := shardcfg.Key2Shard(args.Key)
	v, ok := kv.shards[shard]
	// "freeze" the shard at the source shardgrp, causing that shardgrp to reject Put's for keys in the moving shard
	if ok == false || v.IsFreeze == true {
		kv.mu.Unlock()
		reply.Err = rpc.ErrWrongGroup
		return
	}
	kv.mu.Unlock()
	err, rep := kv.rsm.Submit(*args)
	if err != rpc.OK {
		reply.Err = err
		return
	}
	t, ok := rep.(rpc.PutReply)
	if !ok {
		log.Printf("Put rep.(rpc.PutReply) type casts error")
		reply.Err = rpc.ErrWrongLeader
		return
	}
	reply.Err = t.Err
}

// Freeze the specified shard (i.e., reject future Get/Puts for this
// shard) and return the key/values stored in that shard.
func (kv *KVServer) FreezeShard(args *shardrpc.FreezeShardArgs, reply *shardrpc.FreezeShardReply) {
	// Your code here
	kv.mu.Lock()
	if args.Num < kv.configNum {
		kv.mu.Unlock()
		reply.Err = rpc.ErrVersion
		return
	}
	kv.mu.Unlock()
	err, rep := kv.rsm.Submit(*args)
	if err != rpc.OK {
		reply.Err = err
		return
	}
	t, ok := rep.(shardrpc.FreezeShardReply)
	if !ok {
		log.Printf("FreezeShard rep.(shardrpc.FreezeShardReply) type casts error")
		reply.Err = rpc.ErrWrongLeader
		return
	}
	reply.State = t.State
	reply.Num = t.Num
	reply.Err = t.Err
}

// Install the supplied state for the specified shard.
func (kv *KVServer) InstallShard(args *shardrpc.InstallShardArgs, reply *shardrpc.InstallShardReply) {
	// Your code here
	kv.mu.Lock()
	if args.Num < kv.configNum {
		kv.mu.Unlock()
		reply.Err = rpc.ErrVersion
		return
	}
	kv.mu.Unlock()
	err, rep := kv.rsm.Submit(*args)
	if err != rpc.OK {
		reply.Err = err
		return
	}
	t, ok := rep.(shardrpc.InstallShardReply)
	if !ok {
		log.Printf("InstallShard rep.(shardrpc.InstallShardReply) type casts error")
		reply.Err = rpc.ErrWrongLeader
		return
	}
	reply.Err = t.Err
}

// Delete the specified shard.
func (kv *KVServer) DeleteShard(args *shardrpc.DeleteShardArgs, reply *shardrpc.DeleteShardReply) {
	// Your code here
	kv.mu.Lock()
	if args.Num != kv.configNum {
		kv.mu.Unlock()
		reply.Err = rpc.ErrVersion
		return
	}
	kv.mu.Unlock()
	err, rep := kv.rsm.Submit(*args)
	if err != rpc.OK {
		reply.Err = err
		return
	}
	t, ok := rep.(shardrpc.DeleteShardReply)
	if !ok {
		log.Printf("DeleteShard rep.(shardrpc.DeleteShardReply) type casts error")
		reply.Err = rpc.ErrWrongLeader
		return
	}
	reply.Err = t.Err
}

// StartShardServerGrp starts a server for shardgrp `gid`.
//
// StartShardServerGrp() and MakeRSM() must return quickly, so they should
// start goroutines for any long-running work.
func StartServerShardGrp(servers []*labrpc.ClientEnd, gid tester.Tgid, me int, persister *tester.Persister, maxraftstate int) []any {
	// call labgob.Register on structures you want
	// Go's RPC library to marshall/unmarshall.
	labgob.Register(rpc.PutArgs{})
	labgob.Register(rpc.GetArgs{})
	labgob.Register(shardrpc.FreezeShardArgs{})
	labgob.Register(shardrpc.InstallShardArgs{})
	labgob.Register(shardrpc.DeleteShardArgs{})
	labgob.Register(rsm.Op{})
	labgob.Register(NoOpArgs{})

	kv := &KVServer{
		gid:     gid,
		me:      me,
		shards:  make(map[shardcfg.Tshid]*Shard),
	}
	// 初始化最初 shardcfg.Gid1 的服务器永远所有 shard，然后通过 snapshot 更新最新拥有的 shard
	if gid == shardcfg.Gid1 {
		for i := range shardcfg.NShards {
			kv.shards[shardcfg.Tshid(i)] = &Shard{
				IsFreeze: false,
				KvMap: make(map[string]Value),
			}
		}
	}
	kv.rsm = rsm.MakeRSM(servers, me, persister, maxraftstate, kv)

	// Your code here
	// 重启后提交 no-op 推进 commitIndex，触发日志回放以恢复 shard 状态
	go func() {
		for {
			if _, isLeader := kv.rsm.Raft().GetState(); isLeader {
				kv.rsm.Submit(NoOpArgs{})
				return
			}
			time.Sleep(100 * time.Millisecond)
		}
	}()

	return []any{kv, kv.rsm.Raft()}
}

func NewServer(tc *tester.TesterClnt, ends []*labrpc.ClientEnd, grp tester.Tgid, srv int, persister *tester.Persister) []any {
	return StartServerShardGrp(ends, grp, srv, persister, tester.MaxRaftState)
}

```

```go
// 2a. 定义 NoOpArgs 类型
// 放在 Value struct 之后：
// NoOpArgs is submitted after leader election to trigger Raft log replay.
type NoOpArgs struct{}

// 2b. DoOp 添加 case
// 放在 default 之前：
case NoOpArgs:
    var rep rpc.PutReply
    rep.Err = rpc.OK
    return rep

// 2c. 注册 labgob
// 在 StartServerShardGrp 的注册区末尾添加：
// 必须在注册区末尾加, readPersist 也会用到
labgob.Register(NoOpArgs{})

// 2d. 添加 no-op 提交 goroutine
// 在 kv.rsm = rsm.MakeRSM(...) 之后添加：
// 重启后提交 no-op 推进 commitIndex，触发日志回放以恢复 shard 状态
go func() {
    for {
        if _, isLeader := kv.rsm.Raft().GetState(); isLeader {
            kv.rsm.Submit(NoOpArgs{})
            return
        }
        time.Sleep(100 * time.Millisecond)
    }
}()
```

**③ TestOneConcurrentClerkReliable5A 报错 porcupine.go:113: history is not linearizable**  
	TestManyConcurrentClerkReliable5A 警告 info: linearizability check timed out, assuming history is ok  
	TestOneConcurrentClerkUnreliable5A 报错超时  

```bash
$ make RUN="-run 5A" shardkv
go build -race -o main/kvsrv1d main/kvsrv1d.go
go build -race -o main/shardgrp1d main/shardgrp1d.go
cd shardkv1; go test -timeout 15m -v -race -run 5A
=== RUN   TestInitQuery5A
Test (5A): Init and Query ... (reliable network)...
  ... Passed --  time  0.0s #peers 1 #RPCs     2 #Ops    0
--- PASS: TestInitQuery5A (0.11s)
=== RUN   TestStaticOneShardGroup5A
Test (5A): one shard group ... (reliable network)...
  ... Passed --  time  3.5s #peers 1 #RPCs  1035 #Ops  420
--- PASS: TestStaticOneShardGroup5A (3.58s)
=== RUN   TestJoinBasic5A
Test (5A): a group joins... (reliable network)...
  ... Passed --  time  9.3s #peers 1 #RPCs  5955 #Ops  540
--- PASS: TestJoinBasic5A (9.39s)
=== RUN   TestDeleteBasic5A
Test (5A): delete ... (reliable network)...
  ... Passed --  time  4.5s #peers 1 #RPCs  1953 #Ops  780
--- PASS: TestDeleteBasic5A (4.61s)
=== RUN   TestJoinLeaveBasic5A
Test (5A): basic groups join/leave ... (reliable network)...
  ... Passed --  time 10.1s #peers 1 #RPCs  6136 #Ops  660
--- PASS: TestJoinLeaveBasic5A (10.28s)
=== RUN   TestManyJoinLeaveReliable5A
Test (5A): many groups join/leave ... (reliable network)...
  ... Passed --  time 13.7s #peers 1 #RPCs  4294 #Ops  480
--- PASS: TestManyJoinLeaveReliable5A (13.84s)
=== RUN   TestManyJoinLeaveUnreliable5A
Test (5A): many groups join/leave ... (unreliable network)...
2026/05/15 23:30:22 ChangeConfigTo Put err
  ... Passed --  time 42.8s #peers 1 #RPCs  5497 #Ops  480
--- PASS: TestManyJoinLeaveUnreliable5A (42.89s)
=== RUN   TestShutdown5A
Test (5A): shutdown ... (reliable network)...
  ... Passed --  time  8.5s #peers 1 #RPCs  4571 #Ops  480
--- PASS: TestShutdown5A (8.62s)
=== RUN   TestProgressShutdown5A
Test (5A): progress ... (reliable network)...
  ... Passed --  time  4.8s #peers 1 #RPCs  1133 #Ops  224
--- PASS: TestProgressShutdown5A (4.99s)
=== RUN   TestProgressJoin5A
Test (5A): progress ... (reliable network)...
  ... Passed --  time  9.7s #peers 1 #RPCs  3218 #Ops  884
--- PASS: TestProgressJoin5A (9.82s)
=== RUN   TestOneConcurrentClerkReliable5A
Test (5A): one concurrent clerk reliable... (reliable network)...
info: wrote history visualization to /tmp/porcupine-869764858.html
    porcupine.go:113: history is not linearizable
--- FAIL: TestOneConcurrentClerkReliable5A (20.50s)
=== RUN   TestManyConcurrentClerkReliable5A
Test (5A): many concurrent clerks reliable... (reliable network)...
info: linearizability check timed out, assuming history is ok
  ... Passed --  time 23.0s #peers 1 #RPCs 10052 #Ops 3588
--- PASS: TestManyConcurrentClerkReliable5A (23.17s)
=== RUN   TestOneConcurrentClerkUnreliable5A
Test (5A): one concurrent clerk unreliable ... (unreliable network)...
2026/05/15 23:32:03 ChangeConfigTo Put err
2026/05/15 23:32:08 ChangeConfigTo DeleteShard err
2026/05/15 23:32:08 ChangeConfigTo DeleteShard err
2026/05/15 23:32:09 ChangeConfigTo Put err
2026/05/15 23:32:09 ChangeConfigTo Put err
2026/05/15 23:32:10 ChangeConfigTo DeleteShard err
2026/05/15 23:32:10 ChangeConfigTo DeleteShard err
2026/05/15 23:32:10 ChangeConfigTo DeleteShard err
2026/05/15 23:32:10 ChangeConfigTo DeleteShard err
2026/05/15 23:41:58 aBBOGuYL8OXNgHQdS5tF: dmxsrv.reader: clnt wQm3MbQkIuXRq99-5e3E ReadCall err read unix /tmp/6.5840-aBBOGuYL8OXNgHQdS5tF->@: read: connection reset by peer
panic: test timed out after 15m0s
        running tests:
                TestOneConcurrentClerkUnreliable5A (12m28s)

goroutine 177370 [running]:
testing.(*M).startAlarm.func1()
        /usr/local/go/src/testing/testing.go:2802 +0x605
created by time.goFunc
        /usr/local/go/src/time/sleep.go:215 +0x45

goroutine 1 [chan receive, 12 minutes]:
testing.(*T).Run(0xc0000e8908, {0x8ed28f, 0x22}, 0x8ff738)
        /usr/local/go/src/testing/testing.go:2109 +0xb3e
testing.runTests.func1(0xc0000e8908)
        /usr/local/go/src/testing/testing.go:2585 +0x86
testing.tRunner(0xc0000e8908, 0xc0000f3ad0)
        /usr/local/go/src/testing/testing.go:2036 +0x21d
testing.runTests({0x8e16d0, 0x6}, {0x8e4983, 0xf}, 0xc0000b0528, {0xbbe7e0, 0x17, 0x17}, {0xc279edb68b38dd39, 0xd18c417dfe, ...})
        /usr/local/go/src/testing/testing.go:2583 +0x9ea
testing.(*M).Run(0xc0000fa500)
        /usr/local/go/src/testing/testing.go:2443 +0xf4c
main.main()
        _testmain.go:90 +0x165

goroutine 21 [syscall, 14 minutes]:
os/signal.signal_recv()
        /usr/local/go/src/runtime/sigqueue.go:152 +0x98
os/signal.loop()
        /usr/local/go/src/os/signal/signal_unix.go:23 +0x1d
created by os/signal.Notify.func1.1 in goroutine 1
        /usr/local/go/src/os/signal/signal.go:152 +0x47

goroutine 22 [chan receive, 14 minutes]:
6.5840/tester1.captureSignal.func1()
        /home/zxc/6.5840/src/tester1/annotation.go:589 +0x75
created by 6.5840/tester1.captureSignal in goroutine 1
        /home/zxc/6.5840/src/tester1/annotation.go:588 +0xfd

goroutine 121917 [chan receive, 12 minutes]:
6.5840/shardkv1.concurrentClerk(0xc0000e9448, 0x1, 0x0, {0x8f21f6, 0x2e})
        /home/zxc/6.5840/src/shardkv1/shardkv_test.go:456 +0x3e5
6.5840/shardkv1.TestOneConcurrentClerkUnreliable5A(0xc0000e9448)
        /home/zxc/6.5840/src/shardkv1/shardkv_test.go:474 +0x3a
testing.tRunner(0xc0000e9448, 0x8ff738)
        /usr/local/go/src/testing/testing.go:2036 +0x21d
created by testing.(*T).Run in goroutine 1
        /usr/local/go/src/testing/testing.go:2101 +0xb13

goroutine 29078 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0004927b0, {0xc0008303bd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b69e0, {0xc0008303bd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6a00, {0xc0008303bd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x29)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29022 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0001faae0, {0xc00083013e, 0x2})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc000767c80, {0xc00083013e, 0x2})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc000767ca0, {0xc00083013e, 0x2})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x1)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29064 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000462870, {0xc0008302dd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6660, {0xc0008302dd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6680, {0xc0008302dd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x1b)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29083 [sleep]:
time.Sleep(0x5f5e100)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/kvsrv1.(*Clerk).Get(0xc000017740, {0x8e1958, 0x6})
        /home/zxc/6.5840/src/kvsrv1/client.go:40 +0x479
6.5840/shardkv1/shardctrler.(*ShardCtrler).Query(0xc000893bc0)
        /home/zxc/6.5840/src/shardkv1/shardctrler/shardctrler.go:124 +0xd5
6.5840/shardkv1.(*Clerk).Get(0xc0000b6b20, {0xc00083040d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:56 +0x65
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6b40, {0xc00083040d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x2e)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29072 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000572090, {0xc00083035d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6860, {0xc00083035d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6880, {0xc00083035d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x23)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29048 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0007f6a20, {0xc0008301dd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6000, {0xc0008301dd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6020, {0xc0008301dd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0xb)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29043 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc00051cc90, {0xc00083018e, 0x2})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc000767dc0, {0xc00083018e, 0x2})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc000767de0, {0xc00083018e, 0x2})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x6)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29092 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc00032b170, {0xc00083049d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6d80, {0xc00083049d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6da0, {0xc00083049d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x37)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29045 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0003914a0, {0xc0008301ae, 0x2})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc000767e40, {0xc0008301ae, 0x2})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc000767e60, {0xc0008301ae, 0x2})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x8)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29055 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000226390, {0xc00083024d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6420, {0xc00083024d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6440, {0xc00083024d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x12)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29025 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000283590, {0xc00083016e, 0x2})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc000767d40, {0xc00083016e, 0x2})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc000767d60, {0xc00083016e, 0x2})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x4)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29084 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc00051dd10, {0xc00083041d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6b60, {0xc00083041d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6b80, {0xc00083041d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x2f)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 121918 [select]:
6.5840/labrpc.MakeNetwork.func1()
        /home/zxc/6.5840/src/labrpc/labrpc.go:211 +0x153
created by 6.5840/labrpc.MakeNetwork in goroutine 121917
        /home/zxc/6.5840/src/labrpc/labrpc.go:209 +0x2bf

goroutine 29091 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000477e00, {0xc00083048d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6d40, {0xc00083048d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6d60, {0xc00083048d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x36)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29095 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000738540, {0xc0008304cd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6e40, {0xc0008304cd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6e60, {0xc0008304cd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x3a)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29066 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000573050, {0xc0008302fd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b66e0, {0xc0008302fd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6700, {0xc0008302fd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x1d)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29077 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000477890, {0xc0008303ad, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b69a0, {0xc0008303ad, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b69c0, {0xc0008303ad, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x28)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29074 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000299410, {0xc00083037d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b68e0, {0xc00083037d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6900, {0xc00083037d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x25)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29068 [sleep]:
time.Sleep(0x5f5e100)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/kvsrv1.(*Clerk).Get(0xc000017470, {0x8e1958, 0x6})
        /home/zxc/6.5840/src/kvsrv1/client.go:40 +0x479
6.5840/shardkv1/shardctrler.(*ShardCtrler).Query(0xc000892930)
        /home/zxc/6.5840/src/shardkv1/shardctrler/shardctrler.go:124 +0xd5
6.5840/shardkv1.(*Clerk).Get(0xc0000b6760, {0xc00083031d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:56 +0x65
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6780, {0xc00083031d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x1f)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29069 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0000f9890, {0xc00083032d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b67a0, {0xc00083032d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b67c0, {0xc00083032d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x20)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29094 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc00051d860, {0xc0008304bd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6e00, {0xc0008304bd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6e20, {0xc0008304bd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x39)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29067 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0008b62a0, {0xc00083030d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6720, {0xc00083030d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6740, {0xc00083030d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x1e)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29062 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0007f7c80, {0xc0008302bd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b65e0, {0xc0008302bd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6600, {0xc0008302bd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x19)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29073 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0007398f0, {0xc00083036d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b68a0, {0xc00083036d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b68c0, {0xc00083036d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x24)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29063 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0007cb380, {0xc0008302cd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6620, {0xc0008302cd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6640, {0xc0008302cd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x1a)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29080 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0004634d0, {0xc0008303dd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6a60, {0xc0008303dd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6a80, {0xc0008303dd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x2b)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29024 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000738a20, {0xc00083015e, 0x2})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc000767d00, {0xc00083015e, 0x2})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc000767d20, {0xc00083015e, 0x2})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x3)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29021 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000407c80, {0xc00083012e, 0x2})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc000767c00, {0xc00083012e, 0x2})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc000767c60, {0xc00083012e, 0x2})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x0)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29076 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc00032ab10, {0xc00083039d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6960, {0xc00083039d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6980, {0xc00083039d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x27)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29044 [sleep]:
time.Sleep(0x5f5e100)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/kvsrv1.(*Clerk).Get(0xc000016fd8, {0x8e1958, 0x6})
        /home/zxc/6.5840/src/kvsrv1/client.go:40 +0x479
6.5840/shardkv1/shardctrler.(*ShardCtrler).Query(0xc000790ae0)
        /home/zxc/6.5840/src/shardkv1/shardctrler/shardctrler.go:124 +0xd5
6.5840/shardkv1.(*Clerk).Get(0xc000767e00, {0xc00083019e, 0x2})
        /home/zxc/6.5840/src/shardkv1/client.go:56 +0x65
6.5840/kvtest1.(*TestClerk).Get(0xc000767e20, {0xc00083019e, 0x2})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x7)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29047 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc000390270, {0xc0008301cd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc000767ec0, {0xc0008301cd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc000767ee0, {0xc0008301cd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0xa)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29050 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc00051c7b0, {0xc0008301fd, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b62a0, {0xc0008301fd, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b62e0, {0xc0008301fd, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0xd)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 29085 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc0007ca4e0, {0xc00083042d, 0x3})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0000b6ba0, {0xc00083042d, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6bc0, {0xc00083042d, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x30)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 121905 [sleep]:
time.Sleep(0x2faf080)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/shardkv1/shardgrp.(*Clerk).Get(0xc001e39860, {0xc000019e5e, 0x2})
        /home/zxc/6.5840/src/shardkv1/shardgrp/client.go:43 +0xea
6.5840/shardkv1.(*Clerk).Get(0xc0009ae120, {0xc000019e5e, 0x2})
        /home/zxc/6.5840/src/shardkv1/client.go:70 +0x353
6.5840/kvtest1.(*TestClerk).Get(0xc0009ae160, {0xc000019e5e, 0x2})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/kvtest1.Get(0xc0003f6000, {0x905808, 0xc0009ae160}, {0xc000019e5e, 0x2}, 0xc000f9ca20, 0x0)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:53 +0xbe
6.5840/kvtest1.(*Test).GetJson(0xc001b641e0, {0x905808, 0xc0009ae160}, {0xc000019e5e, 0x2}, 0x0, {0x85ce00, 0xc0004d2c90})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:183 +0xcd
6.5840/kvtest1.(*Test).OnePut(0xc001b641e0, 0x0, {0x905808, 0xc0009ae160}, {0xc000019e5e, 0x2}, 0x3f)
        /home/zxc/6.5840/src/kvtest1/kvtest.go:226 +0x20d
6.5840/kvtest1.(*Test).OneClientPut(0xc001b641e0, 0x0, {0x905808, 0xc0009ae160}, {0xc0008be808, 0x3c, 0xc001cd44b0?}, 0xc001cc1c70)
        /home/zxc/6.5840/src/kvtest1/kvtest.go:286 +0x2f0
6.5840/shardkv1.concurrentClerk.func1.1(0x0, {0x905808, 0xc0009ae160}, 0xc001cc1c70)
        /home/zxc/6.5840/src/shardkv1/shardkv_test.go:441 +0xb2
6.5840/kvtest1.(*Test).runClient(0xc00039ad20?, 0x0, 0xc001cc1ce0, 0xc001cc1c70, {0x905830, 0xc0014d8af0}, 0xc001cd4450)
        /home/zxc/6.5840/src/kvtest1/kvtest.go:156 +0x7e
created by 6.5840/kvtest1.(*Test).SpawnClientsAndWait in goroutine 121880
        /home/zxc/6.5840/src/kvtest1/kvtest.go:169 +0xa5

goroutine 29081 [sleep]:
time.Sleep(0x5f5e100)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/kvsrv1.(*Clerk).Get(0xc0000176e0, {0x8e1958, 0x6})
        /home/zxc/6.5840/src/kvsrv1/client.go:40 +0x479
6.5840/shardkv1/shardctrler.(*ShardCtrler).Query(0xc000893920)
        /home/zxc/6.5840/src/shardkv1/shardctrler/shardctrler.go:124 +0xd5
6.5840/shardkv1.(*Clerk).Get(0xc0000b6aa0, {0xc0008303ed, 0x3})
        /home/zxc/6.5840/src/shardkv1/client.go:56 +0x65
6.5840/kvtest1.(*TestClerk).Get(0xc0000b6ac0, {0xc0008303ed, 0x3})
        /home/zxc/6.5840/src/kvtest1/kvtest.go:49 +0x7d
6.5840/shardkv1.(*Test).checkShutdownSharding.func1(0x2c)
        /home/zxc/6.5840/src/shardkv1/test.go:201 +0xdb
created by 6.5840/shardkv1.(*Test).checkShutdownSharding in goroutine 20611
        /home/zxc/6.5840/src/shardkv1/test.go:200 +0x149

goroutine 121919 [IO wait, 12 minutes]:
internal/poll.runtime_pollWait(0x74368043e000, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0001ce0a0, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Accept(0xc0001ce080)
        /usr/local/go/src/internal/poll/fd_unix.go:613 +0x4ea
net.(*netFD).accept(0xc0001ce080)
        /usr/local/go/src/net/fd_unix.go:150 +0x45
net.(*UnixListener).accept(0xc0014f3da0)
        /usr/local/go/src/net/unixsock_posix.go:172 +0x3e
net.(*UnixListener).Accept(0xc0014f3da0)
        /usr/local/go/src/net/unixsock.go:267 +0x65
6.5840/tester1/sockrpc.(*RPCSrv).listen(0xc00199c6f0)
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:48 +0x1c8
created by 6.5840/tester1/sockrpc.NewRPCSrv in goroutine 121917
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:24 +0x1ff

goroutine 121880 [chan send, 12 minutes]:
6.5840/kvtest1.(*Test).SpawnClientsAndWait(0xc001b641e0, 0x1, 0x4a817c800, 0xc001cd4450)
        /home/zxc/6.5840/src/kvtest1/kvtest.go:173 +0x396
6.5840/shardkv1.concurrentClerk.func1(0xc001bf81c0)
        /home/zxc/6.5840/src/shardkv1/shardkv_test.go:440 +0x130
created by 6.5840/shardkv1.concurrentClerk in goroutine 121917
        /home/zxc/6.5840/src/shardkv1/shardkv_test.go:439 +0x2fd
exit status 2
FAIL    6.5840/shardkv1 900.026s
make: *** [Makefile:37: shardkv] Error 1
```

​	**DoOp 中 GetArgs/PutArgs 空指针 panic**  
​		server.go DoOp 里的 Get/Put 直接解引用 `kv.shards[shard]`，没有检查 shard 是否存在  
​		并发场景下会发生：  
​			1.客户端 Get(x) 到达 → RPC handler 检查 `kv.shards[shard]` 存在 → 通过 → 调 `rsm.Submit(GetArgs)`  
​			2.与此同时，Controller 正在迁移该 shard，Raft 日志里：`DeleteShard` 在 index N，`Get(x)` 在 index N+1  
​			3.RSM Reader 按顺序 apply：先 N（DeleteShard 删掉 shard），再 N+1（Get）  
​			4.`kv.shards[shard]` 返回 nil → `.KvMap` panic  

```go
case rpc.GetArgs:
    var rep rpc.GetReply
    val, ok := kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key]
    if ok {
        rep.Value = val.Value
        rep.Version = val.Version
        rep.Err = rpc.OK
    } else {
        rep.Err = rpc.ErrNoKey
    }
    return rep
case rpc.PutArgs:
    var rep rpc.PutReply
    val, ok := kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key]
    if ok {
        if val.Version == v.Version {
            kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, v.Version + 1}
            rep.Err = rpc.OK
        } else {
            rep.Err = rpc.ErrVersion
        }
    } else {
        if v.Version == 0 {
            kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, 1}
            rep.Err = rpc.OK
        } else {
            rep.Err = rpc.ErrVersion
        }
    }
    return rep
```

​	**修复方案**  
​		GetArgs 和 PutArgs 的 case 都先判断 shard 是否存在  

```go
func (kv *KVServer) DoOp(req any) any {
	// Your code here
	kv.mu.Lock()
	defer kv.mu.Unlock()
	// if kv.gid == tester.Tgid(1){
	// 	log.Printf("gid %v server %v req %v", kv.gid, kv.me, req)
	// }
	switch v := req.(type) {
	case rpc.GetArgs:
		var rep rpc.GetReply
		s, ok := kv.shards[shardcfg.Key2Shard(v.Key)]
		if !ok {
			rep.Err = rpc.ErrWrongGroup
			return rep
		}
		val, ok := s.KvMap[v.Key]
		if ok {
			rep.Value = val.Value
			rep.Version = val.Version
			rep.Err = rpc.OK
		} else {
			rep.Err = rpc.ErrNoKey
		}
		return rep
	case rpc.PutArgs:
		var rep rpc.PutReply
		s, ok := kv.shards[shardcfg.Key2Shard(v.Key)]
		if !ok {
			rep.Err = rpc.ErrWrongGroup // 需要用 PutReply
			return rep
		}
		val, ok := s.KvMap[v.Key]
		if ok {
			if val.Version == v.Version {
				kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, v.Version + 1}
				rep.Err = rpc.OK
			} else {
				rep.Err = rpc.ErrVersion
			}
		} else {
			if v.Version == 0 {
				kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, 1}
				rep.Err = rpc.OK
			} else {
				rep.Err = rpc.ErrVersion
			}
		}
		return rep
	case shardrpc.FreezeShardArgs:
		var rep shardrpc.FreezeShardReply
		w := new(bytes.Buffer)
		e := labgob.NewEncoder(w)
		kv.shards[v.Shard].IsFreeze = true
		kv.shards[v.Shard].ConfigNum = v.Num
		e.Encode(kv.shards[v.Shard].KvMap)
		rep.State = w.Bytes()
		rep.Err = rpc.OK
		rep.Num = v.Num
		return rep
	case shardrpc.InstallShardArgs:
		var rep shardrpc.InstallShardReply
		// 当 v.State 为 nil 时, 也要记录 shard
		kv.shards[v.Shard] = &Shard{
			IsFreeze:  false,
			ConfigNum: v.Num,
		}
		if len(v.State) > 0 {
			r := bytes.NewBuffer(v.State)
			d := labgob.NewDecoder(r)
			var kvMap map[string]Value
			if d.Decode(&kvMap) != nil {
				log.Printf("server %d InstallShard: decode error!", kv.me)
			} else {
				kv.shards[v.Shard].KvMap = kvMap
			}
		} else {
			kv.shards[v.Shard].KvMap = make(map[string]Value)
		}
		// log.Printf("gid %v server %v install shard %v", kv.gid, kv.me, v.Shard)
		rep.Err = rpc.OK
		return rep
	case shardrpc.DeleteShardArgs:
		var rep shardrpc.DeleteShardReply
		delete(kv.shards, v.Shard)
		rep.Err = rpc.OK
		return rep
	case NoOpArgs:
		var rep rpc.PutReply
		rep.Err = rpc.OK
		return rep
	default:
		log.Printf("server %d DoOp error: unknown type", kv.me)
	}
	return nil
}
```

​	**还是报相同的错误**  
​		DoOp 中存在竞争条件导致 Put 操作丢失  
​		PutArgs 在 DoOp 中不检查 IsFreeze  
​		server.go 的 `case rpc.PutArgs` 在 DoOp（即在 Raft 日志中提交后）没有检查 `IsFreeze`。以下是出问题的时序：  
​			1.Controller 调用 `FreezeShard`，Raft 在 index N 提交，`DoOp` 中设置`IsFreeze=true` 并编码 KvMap（此时还没有 Put X）  
​			2.Client 的 `Put("X")` 在 RPC handler 层检查了 `IsFreeze`，但 handler 在`rsm.Submit` 之前检查——此处有 race：handler 读到的 `IsFreeze=false` 先通过了，然后才 Submit 给 Raft  
​			3.这个 Put 在 Raft index N+1 提交，`DoOp` 中因为没有 `IsFreeze` 检查，直接修改了 KvMap  
​			4.Controller 拿到的是 index N 时编码的 KvMap（没有 Put X），安装到新 group  
​			5.Put X 的客户端收到 OK，但后续 Get X 在新 group 得到旧值 —— 线性化被破坏  

```go
case rpc.PutArgs:
    var rep rpc.PutReply
    s, ok := kv.shards[shardcfg.Key2Shard(v.Key)]
    if !ok {
        rep.Err = rpc.ErrWrongGroup // 需要用 PutReply
        return rep
    }
    val, ok := s.KvMap[v.Key]
    if ok {
        if val.Version == v.Version {
            kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, v.Version + 1}
            rep.Err = rpc.OK
        } else {
            rep.Err = rpc.ErrVersion
        }
    } else {
        if v.Version == 0 {
            kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, 1}
            rep.Err = rpc.OK
        } else {
            rep.Err = rpc.ErrVersion
        }
    }
    return rep
```

​	**修复方案**  
​		PutArgs DoOp 中检查 `IsFreeze`  

```go
func (kv *KVServer) DoOp(req any) any {
	// Your code here
	kv.mu.Lock()
	defer kv.mu.Unlock()
	// if kv.gid == tester.Tgid(1){
	// 	log.Printf("gid %v server %v req %v", kv.gid, kv.me, req)
	// }
	switch v := req.(type) {
	case rpc.GetArgs:
		var rep rpc.GetReply
		s, ok := kv.shards[shardcfg.Key2Shard(v.Key)]
		if !ok {
			rep.Err = rpc.ErrWrongGroup
			return rep
		}
		val, ok := s.KvMap[v.Key]
		if ok {
			rep.Value = val.Value
			rep.Version = val.Version
			rep.Err = rpc.OK
		} else {
			rep.Err = rpc.ErrNoKey
		}
		return rep
	case rpc.PutArgs:
		var rep rpc.PutReply
		s, ok := kv.shards[shardcfg.Key2Shard(v.Key)]
		// 检查 shard 是否存在（nil pointer dereference）
		// 检查 IsFreeze，以防导致 freeze 之后的 Put 仍然被执行
		if !ok || s.IsFreeze == true {
			rep.Err = rpc.ErrWrongGroup // 需要用 PutReply
			return rep
		}
		val, ok := s.KvMap[v.Key]
		if ok {
			if val.Version == v.Version {
				kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, v.Version + 1}
				rep.Err = rpc.OK
			} else {
				rep.Err = rpc.ErrVersion
			}
		} else {
			if v.Version == 0 {
				kv.shards[shardcfg.Key2Shard(v.Key)].KvMap[v.Key] = Value{v.Value, 1}
				rep.Err = rpc.OK
			} else {
				rep.Err = rpc.ErrVersion
			}
		}
		return rep
	case shardrpc.FreezeShardArgs:
		var rep shardrpc.FreezeShardReply
		w := new(bytes.Buffer)
		e := labgob.NewEncoder(w)
		kv.shards[v.Shard].IsFreeze = true
		kv.shards[v.Shard].ConfigNum = v.Num
		e.Encode(kv.shards[v.Shard].KvMap)
		rep.State = w.Bytes()
		rep.Err = rpc.OK
		rep.Num = v.Num
		return rep
	case shardrpc.InstallShardArgs:
		var rep shardrpc.InstallShardReply
		// 当 v.State 为 nil 时, 也要记录 shard
		kv.shards[v.Shard] = &Shard{
			IsFreeze:  false,
			ConfigNum: v.Num,
		}
		if len(v.State) > 0 {
			r := bytes.NewBuffer(v.State)
			d := labgob.NewDecoder(r)
			var kvMap map[string]Value
			if d.Decode(&kvMap) != nil {
				log.Printf("server %d InstallShard: decode error!", kv.me)
			} else {
				kv.shards[v.Shard].KvMap = kvMap
			}
		} else {
			kv.shards[v.Shard].KvMap = make(map[string]Value)
		}
		// log.Printf("gid %v server %v install shard %v", kv.gid, kv.me, v.Shard)
		rep.Err = rpc.OK
		return rep
	case shardrpc.DeleteShardArgs:
		var rep shardrpc.DeleteShardReply
		delete(kv.shards, v.Shard)
		rep.Err = rpc.OK
		return rep
	case NoOpArgs:
		var rep rpc.PutReply
		rep.Err = rpc.OK
		return rep
	default:
		log.Printf("server %d DoOp error: unknown type", kv.me)
	}
	return nil
}
```

​	TestOneConcurrentClerkReliable5A 和 TestManyConcurrentClerkReliable5A 测试通过  
​	TestOneConcurrentClerkUnreliable5A 和 TestManyConcurrentClerkUnreliable5A 报错 porcupine.go:113: history is not linearizable  

```bash
$ make RUN="-run 5A" shardkv
go build -race -o main/kvsrv1d main/kvsrv1d.go
go build -race -o main/shardgrp1d main/shardgrp1d.go
cd shardkv1; go test -timeout 15m -v -race -run 5A
=== RUN   TestInitQuery5A
Test (5A): Init and Query ... (reliable network)...
  ... Passed --  time  0.0s #peers 1 #RPCs     2 #Ops    0
--- PASS: TestInitQuery5A (0.11s)
=== RUN   TestStaticOneShardGroup5A
Test (5A): one shard group ... (reliable network)...
  ... Passed --  time  3.4s #peers 1 #RPCs  1041 #Ops  420
--- PASS: TestStaticOneShardGroup5A (3.50s)
=== RUN   TestJoinBasic5A
Test (5A): a group joins... (reliable network)...
  ... Passed --  time  9.1s #peers 1 #RPCs  6480 #Ops  540
--- PASS: TestJoinBasic5A (9.24s)
=== RUN   TestDeleteBasic5A
Test (5A): delete ... (reliable network)...
  ... Passed --  time  4.2s #peers 1 #RPCs  1938 #Ops  780
--- PASS: TestDeleteBasic5A (4.38s)
=== RUN   TestJoinLeaveBasic5A
Test (5A): basic groups join/leave ... (reliable network)...
  ... Passed --  time 10.3s #peers 1 #RPCs  5952 #Ops  660
--- PASS: TestJoinLeaveBasic5A (10.40s)
=== RUN   TestManyJoinLeaveReliable5A
Test (5A): many groups join/leave ... (reliable network)...
  ... Passed --  time 14.0s #peers 1 #RPCs  4947 #Ops  480
--- PASS: TestManyJoinLeaveReliable5A (14.11s)
=== RUN   TestManyJoinLeaveUnreliable5A
Test (5A): many groups join/leave ... (unreliable network)...
2026/05/16 00:37:56 ChangeConfigTo DeleteShard err
2026/05/16 00:37:56 ChangeConfigTo DeleteShard err
2026/05/16 00:37:56 ChangeConfigTo DeleteShard err
2026/05/16 00:37:59 ChangeConfigTo Put err
2026/05/16 00:38:15 ChangeConfigTo DeleteShard err
2026/05/16 00:38:15 ChangeConfigTo DeleteShard err
  ... Passed --  time 43.1s #peers 1 #RPCs  5657 #Ops  480
--- PASS: TestManyJoinLeaveUnreliable5A (43.19s)
=== RUN   TestShutdown5A
Test (5A): shutdown ... (reliable network)...
  ... Passed --  time  7.9s #peers 1 #RPCs  4201 #Ops  480
--- PASS: TestShutdown5A (8.07s)
=== RUN   TestProgressShutdown5A
Test (5A): progress ... (reliable network)...
  ... Passed --  time  4.9s #peers 1 #RPCs  1118 #Ops  224
--- PASS: TestProgressShutdown5A (5.09s)
=== RUN   TestProgressJoin5A
Test (5A): progress ... (reliable network)...
  ... Passed --  time  9.3s #peers 1 #RPCs  3179 #Ops  884
--- PASS: TestProgressJoin5A (9.48s)
=== RUN   TestOneConcurrentClerkReliable5A
Test (5A): one concurrent clerk reliable... (reliable network)...
  ... Passed --  time 20.3s #peers 1 #RPCs  6563 #Ops 2292
--- PASS: TestOneConcurrentClerkReliable5A (20.46s)
=== RUN   TestManyConcurrentClerkReliable5A
Test (5A): many concurrent clerks reliable... (reliable network)...
  ... Passed --  time 22.4s #peers 1 #RPCs 10144 #Ops 3616
--- PASS: TestManyConcurrentClerkReliable5A (22.50s)
=== RUN   TestOneConcurrentClerkUnreliable5A
Test (5A): one concurrent clerk unreliable ... (unreliable network)...
2026/05/16 00:39:39 ChangeConfigTo Put err
info: wrote history visualization to /tmp/porcupine-4034820072.html
    porcupine.go:113: history is not linearizable
--- FAIL: TestOneConcurrentClerkUnreliable5A (20.48s)
=== RUN   TestManyConcurrentClerkUnreliable5A
Test (5A): many concurrent clerks unreliable... (unreliable network)...
2026/05/16 00:39:53 ChangeConfigTo Put err
2026/05/16 00:40:02 ChangeConfigTo DeleteShard err
2026/05/16 00:40:02 ChangeConfigTo DeleteShard err
info: wrote history visualization to /tmp/porcupine-1411034426.html
    porcupine.go:113: history is not linearizable
--- FAIL: TestManyConcurrentClerkUnreliable5A (22.95s)
FAIL
exit status 1
FAIL    6.5840/shardkv1 193.984s
make: *** [Makefile:37: shardkv] Error 1
```



## Part B: Handling a failed controller



## Part C: Concurrent configuration changes



## Part D: Extend your solution