package rsm

import (
	"sync"
	"time"

	"6.5840/kvsrv1/rpc"
	"6.5840/labrpc"
	raft "6.5840/raft1"
	"6.5840/raftapi"
	tester "6.5840/tester1"
)

type Op struct {
	// Your definitions here.
	// Field names must start with capital letters,
	// otherwise RPC will break.
	Me  int
	Id  int
	Req any
}

// A server (i.e., ../server.go) that wants to replicate itself calls
// MakeRSM and must implement the StateMachine interface.  This
// interface allows the rsm package to interact with the server for
// server-specific operations: the server must implement DoOp to
// execute an operation (e.g., a Get or Put request), and
// Snapshot/Restore to snapshot and restore the server's state.
type StateMachine interface {
	DoOp(any) any
	Snapshot() []byte
	Restore([]byte)
}

type applyResult struct {
	op    Op
	reply any
}

type RSM struct {
	mu           sync.Mutex
	me           int
	rf           raftapi.Raft
	applyCh      chan raftapi.ApplyMsg
	maxraftstate int // snapshot if log grows this big
	sm           StateMachine
	// Your definitions here.
	id          int                      // a unique identifier in Op structure
	notifyChans map[int]chan applyResult // 每个 Index 对应一个专属通道
}

// servers[] contains the ports of the set of
// servers that will cooperate via Raft to
// form the fault-tolerant key/value service.
//
// me is the index of the current server in servers[].
//
// the k/v server should store snapshots through the underlying Raft
// implementation, which should call persister.SaveStateAndSnapshot() to
// atomically save the Raft state along with the snapshot.
// The RSM should snapshot when Raft's saved state exceeds maxraftstate bytes,
// in order to allow Raft to garbage-collect its log. if maxraftstate is -1,
// you don't need to snapshot.
//
// MakeRSM() must return quickly, so it should start goroutines for
// any long-running work.
func MakeRSM(servers []*labrpc.ClientEnd, me int, persister *tester.Persister, maxraftstate int, sm StateMachine) *RSM {
	rsm := &RSM{
		me:           me,
		maxraftstate: maxraftstate,
		applyCh:      make(chan raftapi.ApplyMsg),
		sm:           sm,
		notifyChans:  make(map[int]chan applyResult),
	}
	if !tester.UseRaftStateMachine {
		rsm.rf = raft.Make(servers, me, persister, rsm.applyCh)
	}

	go rsm.Reader()
	return rsm
}

func (rsm *RSM) Raft() raftapi.Raft {
	return rsm.rf
}

// Submit a command to Raft, and wait for it to be committed.  It
// should return ErrWrongLeader if client should find new leader and
// try again.
func (rsm *RSM) Submit(req any) (rpc.Err, any) {

	// Submit creates an Op structure to run a command through Raft;
	// for example: op := Op{Me: rsm.me, Id: id, Req: req}, where req
	// is the argument to Submit and id is a unique id for the op.

	// your code here
	rsm.mu.Lock()
	rsm.id += 1
	op := Op{Me: rsm.me, Id: rsm.id, Req: req}
	// 带着锁调用 Start 并写入 map
	// 防止 Start 返回极快，导致 Reader 在通道塞入 map 前就消费了日志，从而造成回复丢失和超时
	idx, _, isLeader := rsm.rf.Start(op)
	if !isLeader {
		rsm.mu.Unlock()
		return rpc.ErrWrongLeader, nil
	}

	ch := make(chan applyResult, 1)
	rsm.notifyChans[idx] = ch
	rsm.mu.Unlock() // 安全放入 map 后再解锁！

	// 等待日志提交，同时周期性检查领导权是否已丧失
	// 在 Leader 被分区的情况下，提交永远不会完成（无法获得多数派），但我们不能使用固定超时，否则在 TestLeaderPartition4A 中，500ms 超时会在新 Leader 选举完成前触发，导致测试失败
	// 方案是等到日志真正被提交（通过 ch），或者检测到本节点不再是 Leader
	for {
		select {
		case res := <-ch:
			if res.op.Me == op.Me && res.op.Id == op.Id {
				return rpc.OK, res.reply
			}
			// log.Printf("op change")
			return rpc.ErrWrongLeader, nil

		case <-time.After(100 * time.Millisecond):
			// 超时说明当前节点遭遇了网络分区（假死 Leader）或日志被后续 Leader 覆盖。
			// 果断清理通道并让 Client 重试，绝对不要死循环检查 isleader 导致测试卡死。
			_, isLeader := rsm.rf.GetState()
			if !isLeader {
				rsm.mu.Lock()
				delete(rsm.notifyChans, idx)
				rsm.mu.Unlock()
				return rpc.ErrWrongLeader, nil
			}
		}
	}
}

func (rsm *RSM) Reader() {
	var lastSnapshotIndex int // 跟踪最近的快照索引
	for true {
		msg := <-rsm.applyCh
		if msg.CommandValid == true {
			// log.Printf("rsm.go Reader server %v msg %v", rsm.me, msg)
			// log.Printf("server %d msg Op %d index %d", rsm.me, msg.Command, msg.CommandIndex)
			op := msg.Command.(Op)
			rsm.mu.Lock()
			if msg.CommandIndex > lastSnapshotIndex { // ← 跳过过期消息
				result := rsm.sm.DoOp(op.Req) // 传入 Req 而不是 Op
				// log.Printf("server %d result %s", rsm.me, result)
				ch, ok := rsm.notifyChans[msg.CommandIndex]
				if ok {
					ch <- applyResult{op: op, reply: result}
					delete(rsm.notifyChans, msg.CommandIndex) // 发送完毕即清理
				}
				// Each server takes snapshots independently, covering just the committed entries in its log
				if rsm.maxraftstate != -1 && rsm.maxraftstate < rsm.rf.PersistBytes() {
					// log.Printf("server %v snapshot", rsm.me)
					snapShot := rsm.sm.Snapshot()
					// log.Printf("server %d rsm.maxraftstate %d rsm.rf.PersistBytes() %d", rsm.me, rsm.maxraftstate, rsm.rf.PersistBytes())
					rsm.rf.Snapshot(msg.CommandIndex, snapShot)
					// log.Printf("server %d rsm.maxraftstate %d rsm.rf.PersistBytes() %d", rsm.me, rsm.maxraftstate, rsm.rf.PersistBytes())
				}
			}
			rsm.mu.Unlock()
		} else if msg.SnapshotValid == true {
			// log.Printf("server %d restore snapShot", rsm.me)
			rsm.sm.Restore(msg.Snapshot)
			lastSnapshotIndex = msg.SnapshotIndex // ← 更新快照索引
		}

	}
}
