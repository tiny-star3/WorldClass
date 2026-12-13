package kvraft

import (
	"bytes"
	"log"
	"sync"

	"6.5840/kvraft1/rsm"
	"6.5840/kvsrv1/rpc"
	"6.5840/labgob"
	"6.5840/labrpc"
	tester "6.5840/tester1"
)

type Value struct {
	Value   string
	Version rpc.Tversion
}

type KVServer struct {
	me  int
	rsm *rsm.RSM

	// Your definitions here.
	kvMap map[string]Value
	mu    sync.Mutex
}

// To type-cast req to the right type, take a look at Go's type switches or type
// assertions below:
//
// https://go.dev/tour/methods/16
// https://go.dev/tour/methods/15
func (kv *KVServer) DoOp(req any) any {
	// Your code here
	kv.mu.Lock()
	defer kv.mu.Unlock()
	// log.Printf("req %s", req)
	switch v := req.(type) {
	case rpc.GetArgs:
		var rep rpc.GetReply
		val, ok := kv.kvMap[v.Key]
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
		val, ok := kv.kvMap[v.Key]
		if ok {
			if val.Version == v.Version {
				kv.kvMap[v.Key] = Value{v.Value, v.Version + 1}
				rep.Err = rpc.OK
			} else {
				rep.Err = rpc.ErrVersion
			}
		} else {
			if v.Version == 0 {
				kv.kvMap[v.Key] = Value{v.Value, 1}
				rep.Err = rpc.OK
			} else {
				// 找不到Key且请求携带的Version!=0，这是典型的版本错误，而不是NoKey
				rep.Err = rpc.ErrVersion
			}
		}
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
	e.Encode(kv.kvMap)
	kv.mu.Unlock()
	// log.Printf("server %d SnapShot Encode", kv.me)
	snapShot := w.Bytes()
	return snapShot
}

func (kv *KVServer) Restore(data []byte) {
	// Your code here
	r := bytes.NewBuffer(data)
	d := labgob.NewDecoder(r)
	var kvMap map[string]Value
	// d.Decode(&xxx) 会返回一个 error 对象
	if d.Decode(&kvMap) != nil {
		// 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
		log.Printf("server %d Restore: decode error!", kv.me)
	} else {
		kv.mu.Lock()
		kv.kvMap=kvMap
		kv.mu.Unlock()
	}
}

func (kv *KVServer) Get(args *rpc.GetArgs, reply *rpc.GetReply) {
	// Your code here. Use kv.rsm.Submit() to submit args
	// You can use go's type casts to turn the any return value
	// of Submit() into a GetReply: rep.(rpc.GetReply)
	err, rep := kv.rsm.Submit(*args)
	if err != rpc.OK {
		reply.Err = err
		return
	}
	t, ok := rep.(rpc.GetReply)
	// 增加保护机制，防止强转失败导致后续读取出错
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
	// Your code here. Use kv.rsm.Submit() to submit args
	// You can use go's type casts to turn the any return value
	// of Submit() into a PutReply: rep.(rpc.PutReply)
	err, rep := kv.rsm.Submit(*args)
	if err != rpc.OK {
		reply.Err = err
		return
	}
	t, ok := rep.(rpc.PutReply)
	// 增加保护机制
	if !ok {
		log.Printf("Put rep.(rpc.PutReply) type casts error")
		reply.Err = rpc.ErrWrongLeader
		return
	}
	reply.Err = t.Err
}

// StartKVServer() and MakeRSM() must return quickly, so they should
// start goroutines for any long-running work.
func StartKVServer(servers []*labrpc.ClientEnd, gid tester.Tgid, me int, persister *tester.Persister, maxraftstate int) []any {
	// call labgob.Register on structures you want
	// Go's RPC library to marshall/unmarshall.
	labgob.Register(rsm.Op{})
	labgob.Register(rpc.PutArgs{})
	labgob.Register(rpc.GetArgs{})

	kv := &KVServer{me: me,
		kvMap: make(map[string]Value),
	}

	kv.rsm = rsm.MakeRSM(servers, me, persister, maxraftstate, kv)
	// You may need initialization code here.
	return []any{kv, kv.rsm.Raft()}
}

func NewServer(tc *tester.TesterClnt, ends []*labrpc.ClientEnd, grp tester.Tgid, srv int, persister *tester.Persister) []any {
	return StartKVServer(ends, Gid, srv, persister, tester.MaxRaftState)
}
