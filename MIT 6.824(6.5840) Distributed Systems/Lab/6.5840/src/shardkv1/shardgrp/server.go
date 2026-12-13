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

type Shard struct {
	KvMap     map[string]Value
	IsFreeze  bool          // true 表示 freeze
	ConfigNum shardcfg.Tnum // 每个 shard 一个 configNum, 如果只有一个全局的，涉及同一个 shardgrp 的多个分片变动将无法区分，尤其是 DeleteShard
}

type KVServer struct {
	me  int
	rsm *rsm.RSM
	gid tester.Tgid

	// Your code here
	mu sync.Mutex
	// configNum shardcfg.Tnum
	shards map[shardcfg.Tshid]*Shard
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

func (kv *KVServer) Snapshot() []byte {
	// Your code here
	w := new(bytes.Buffer)
	e := labgob.NewEncoder(w)
	kv.mu.Lock()
	e.Encode(kv.shards)
	kv.mu.Unlock()
	return w.Bytes()
}

func (kv *KVServer) Restore(data []byte) {
	// Your code here
	r := bytes.NewBuffer(data)
	d := labgob.NewDecoder(r)
	var shards map[shardcfg.Tshid]*Shard
	if d.Decode(&shards) != nil {
		log.Printf("server %d Restore: decode error!", kv.me)
	} else {
		kv.mu.Lock()
		kv.shards = shards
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
	shard, ok := kv.shards[args.Shard]
	if ok == false || args.Num <= shard.ConfigNum {
		// 过时的 FreezeShard 或者 FreezeShard 已经删除, 任务已经完成
		kv.mu.Unlock()
		reply.Err = rpc.OK
		// state 仍然需要传递, 回复在中途可能丢失了
		if ok == true {
			w := new(bytes.Buffer)
			e := labgob.NewEncoder(w)
			e.Encode(shard.KvMap)
			reply.State = w.Bytes()
			reply.Num = shard.ConfigNum
		}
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
	shard, ok := kv.shards[args.Shard]
	if ok == true && args.Num <= shard.ConfigNum {
		// 过时的 InstallShard 或者 InstallShard 已经 install, 任务已经完成
		kv.mu.Unlock()
		reply.Err = rpc.OK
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
	shard, ok := kv.shards[args.Shard]
	if ok == false || args.Num < shard.ConfigNum {
		// 过时的 DeleteShard 或者 DeleteShard 已经删除, 任务已经完成
		kv.mu.Unlock()
		reply.Err = rpc.OK
		return
	} else if args.Num > shard.ConfigNum || shard.IsFreeze == false {
		// 未 freeze 无法删除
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
	// 必须在注册区末尾加, readPersist 也会用到
	labgob.Register(NoOpArgs{})

	kv := &KVServer{
		gid:    gid,
		me:     me,
		shards: make(map[shardcfg.Tshid]*Shard),
	}
	// 初始化最初 shardcfg.Gid1 的服务器永远所有 shard，然后通过 snapshot 更新最新拥有的 shard
	if gid == shardcfg.Gid1 {
		for i := range shardcfg.NShards {
			kv.shards[shardcfg.Tshid(i)] = &Shard{
				IsFreeze: false,
				KvMap:    make(map[string]Value),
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
