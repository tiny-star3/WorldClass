# Lab 4: Fault-tolerant Key/Value Service

**实验原址**：[6.5840 Lab 4: Fault-tolerant Key/Value Service](https://pdos.csail.mit.edu/6.824/labs/lab-kvraft1.html)  
非常感谢老师的付出和开源，以下是作业介绍和我的实现(特别感谢 Google AI Studio 和 Gemini，VS Code+Claude Code+Deepseek 提供远程指导😝)   

<img src="Lab4 Fault-tolerant KeyValue Service/image-20260508130451500.png" alt="image-20260508130451500" style="zoom:80%;" />
[kvraft.pdf](https://pdos.csail.mit.edu/6.824/figs/kvraft.pdf)

## Part A: replicated state machine (RSM)

### 通过测试代码

```go
package rsm

import (
	"sync"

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

type RSM struct {
	mu           sync.Mutex
	me           int
	rf           raftapi.Raft
	applyCh      chan raftapi.ApplyMsg
	maxraftstate int // snapshot if log grows this big
	sm           StateMachine
	// Your definitions here.
	id       int      // a unique identifier in Op structure
	readerCh chan any // Leader 在 Reader 和 Submit 之间传递 Doop() 返回值
	// ops      []Op     // 应用的指令
	applyDict map[int]Op // 应用的指令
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
		readerCh:     make(chan any),
		applyDict:    make(map[int]Op),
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
	idx, term, isLeader := rsm.rf.Start(op.Req)
	rsm.applyDict[idx] = op
	// if idx-rsm.applyIdx < len(rsm.ops) {
	// 	rsm.ops[idx-rsm.applyIdx] = op
	// } else {
	// 	rsm.ops = append(rsm.ops, op)
	// }
	rsm.mu.Unlock()
	if isLeader == true {
		for true {
			select {
			case result := <-rsm.readerCh:
				return rpc.OK, result
			default:
				nowterm, isleader := rsm.rf.GetState()
				// detect that it has lost leadership, by noticing that Raft's term has changed or a different request has appeared at the index returned by Start()
				rsm.mu.Lock()
				if isleader == false || term != nowterm || rsm.applyDict[idx] != op {
					rsm.mu.Unlock()
					return rpc.ErrWrongLeader, nil
				}
				rsm.mu.Unlock()
			}
		}
	}
	return rpc.ErrWrongLeader, nil // i'm dead, try another server.
}

func (rsm *RSM) Reader() {
	for true {
		msg := <-rsm.applyCh
		if msg.CommandValid == true {
			result := rsm.sm.DoOp(msg.Command)
			rsm.mu.Lock()
			_, exists := rsm.applyDict[msg.CommandIndex]
			if !exists {
				rsm.mu.Unlock()
				continue
			}
			rsm.mu.Unlock()
			_, isleader := rsm.rf.GetState()
			if isleader == true {
				rsm.readerCh <- result
			}
		}

	}
}

```

```bash
$ make RUN="-run 4A" rsm1
go build -race -o main/rsm1d main/rsm1d.go
cd kvraft1/rsm; go test -v -race -run 4A
=== RUN   TestBasic4A
Test RSM basic (reliable network)...
  ... Passed --  time  2.7s #peers 3 #RPCs    62 #Ops   10
--- PASS: TestBasic4A (3.00s)
=== RUN   TestConcurrent4A
Test concurrent submit (reliable network)...
  ... Passed --  time  0.7s #peers 3 #RPCs   108 #Ops   50
--- PASS: TestConcurrent4A (1.06s)
=== RUN   TestLeaderFailure4A
Test Leader Failure (reliable network)...
  ... Passed --  time  1.2s #peers 3 #RPCs    32 #Ops    2
--- PASS: TestLeaderFailure4A (1.56s)
=== RUN   TestLeaderPartition4A
Test Leader Partition (reliable network)...
2026/05/04 22:38:54 partition leader 1
  ... Passed --  time  2.3s #peers 3 #RPCs   260 #Ops    2
--- PASS: TestLeaderPartition4A (2.64s)
=== RUN   TestRestartReplay4A
Test Restart (reliable network)...
  ... Passed --  time 28.0s #peers 3 #RPCs   626 #Ops  101
--- PASS: TestRestartReplay4A (28.28s)
=== RUN   TestShutdown4A
Test Shutdown (reliable network)...
  ... Passed --  time 10.1s #peers 3 #RPCs     0 #Ops    0
--- PASS: TestShutdown4A (10.37s)
=== RUN   TestRestartSubmit4A
Test Restart and submit (reliable network)...
  ... Passed --  time 38.8s #peers 3 #RPCs   642 #Ops  102
--- PASS: TestRestartSubmit4A (39.59s)
PASS
ok      6.5840/kvraft1/rsm      87.526s
```

### 错误分析

```bash
2026/05/04 21:11:56 qUz45Fw7pEym-GY-ViKo: dmxsrv.reader: clnt gWCvLzazyXkHGT8va55g ReadCall err read unix /tmp/6.5840-qUz45Fw7pEym-GY-ViKo->@: read: connection reset by peer
```

**连接被对端重置（Reset）**  
	测试框架正在“杀掉”服务器  
	测试程序（Tester）会不断地：  
		随机关闭（Kill）某些 KVServer  
		制造网络分区（Partition）  
		后果：当 Client 正在通过 RPC 与 Server A 说话时，Tester 突然把 Server A 杀掉了。Client 端的 RPC 库尝试读取响应，但发现 Socket 已经被强行关闭，于是报错 connection reset by peer  
	如果你最后看到的是 PASS：  
		那么这个报错就是正常的干扰信息。它说明你的系统成功处理了服务器宕机，Client 随后重试并找到了新的 Leader  

## Part B: Key/value service without snapshots

### 通过测试代码

```go
// raft.go
package raft

// The file ../raftapi/raftapi.go defines the interface that raft must
// expose to servers (or the tester), but see comments below for each
// of these functions for more details.
//
// In addition,  Make() creates a new raft peer that implements the
// raft interface.

import (
	//	"bytes"

	"bytes"
	"math/rand"
	"sync"
	"time"

	//	"6.5840/labgob"
	"6.5840/labgob"
	"6.5840/labrpc"
	"6.5840/raftapi"
	tester "6.5840/tester1"
)

type LogEntry struct {
	Command interface{}
	Term    int
}

// A Go object implementing a single Raft peer.
type Raft struct {
	mu        sync.Mutex          // Lock to protect shared access to this peer's state
	peers     []*labrpc.ClientEnd // RPC end points of all peers
	persister *tester.Persister   // Object to hold this peer's persisted state
	me        int                 // this peer's index into peers[]

	// Your data here (3A, 3B, 3C).
	// Look at the paper's Figure 2 for a description of what
	// state a Raft server must maintain.
	// latest term server has seen (initialized to 0 on first boot, increases monotonically)
	currentTerm int
	// candidateId that received vote in current term (or null if none)
	votedFor int
	// log entries; each entry contains command for state machine, and term when entry was received by leader (first index is 1)
	log []LogEntry
	// 日志起始索引, 由于 index 为 0 处为 dummy Entry(无 snapShot 是 Term 为 0 的 Entry, 有 snapShot 是 snapShot 最后一个 Entry), 所以实际上是日志起始索引-1
	X int
	// 快照
	snapShot []byte

	// index of highest log entry known to be committed (initialized to 0, increases monotonically)
	commitIndex int
	// index of highest log entry applied to state machine (initialized to 0, increases monotonically)
	lastApplied int

	// for each server, index of the next log entry to send to that server (initialized to leader last log index + 1)
	nextIndex []int
	// for each server, index of highest log entry known to be replicated on server (initialized to 0, increases monotonically)
	matchIndex []int

	// 记录最后一次听到 Leader 或授予投票的时间
	lastHeartbeat time.Time
	// 0 表示 Leader, 1 表示 Candidate, 2 表示 Follower
	state int

	// applyCh is a channel on which the tester or service expects Raft to send ApplyMsg messages
	applyCh chan raftapi.ApplyMsg
	// 在更新 commitIndex 的地方唤醒 serverTask
	applyCond *sync.Cond
}

// return currentTerm and whether this server
// believes it is the leader.
func (rf *Raft) GetState() (int, bool) {

	var term int
	var isleader bool
	// Your code here (3A).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	term = rf.currentTerm
	isleader = (rf.state == 0)

	return term, isleader
}

// save Raft's persistent state to stable storage,
// where it can later be retrieved after a crash and restart.
// see paper's Figure 2 for a description of what should be persistent.
// before you've implemented snapshots, you should pass nil as the
// second argument to persister.Save().
// after you've implemented snapshots, pass the current snapshot
// (or nil if there's not yet a snapshot).
func (rf *Raft) persist() {
	// Your code here (3C).
	// Example:
	// w := new(bytes.Buffer)
	// e := labgob.NewEncoder(w)
	// e.Encode(rf.xxx)
	// e.Encode(rf.yyy)
	// raftstate := w.Bytes()
	// rf.persister.Save(raftstate, nil)
	// DPrintf("server %d persist", rf.me)
	w := new(bytes.Buffer)
	e := labgob.NewEncoder(w)
	// rf.mu.Lock()
	e.Encode(rf.currentTerm)
	e.Encode(rf.votedFor)
	e.Encode(rf.log)
	e.Encode(rf.X)
	// rf.mu.Unlock()
	// DPrintf("server %d persist Encode", rf.me)
	raftstate := w.Bytes()
	rf.persister.Save(raftstate, rf.snapShot)
	// DPrintf("server %d persist finined", rf.me)
}

// restore previously persisted state.
func (rf *Raft) readPersist(data []byte) {
	if data == nil || len(data) < 1 { // bootstrap without any state?
		return
	}
	// Your code here (3C).
	// Example:
	// r := bytes.NewBuffer(data)
	// d := labgob.NewDecoder(r)
	// var xxx
	// var yyy
	// if d.Decode(&xxx) != nil ||
	//    d.Decode(&yyy) != nil {
	//   error...
	// } else {
	//   rf.xxx = xxx
	//   rf.yyy = yyy
	// }
	r := bytes.NewBuffer(data)
	d := labgob.NewDecoder(r)
	var currentTerm int
	var votedFor int
	var log []LogEntry
	var X int
	// d.Decode(&xxx) 会返回一个 error 对象
	if d.Decode(&currentTerm) != nil ||
		d.Decode(&votedFor) != nil ||
		d.Decode(&log) != nil ||
		d.Decode(&X) != nil {
		// 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
		DPrintf("server %d readPersist: decode error!", rf.me)
	} else {
		rf.mu.Lock()
		rf.currentTerm = currentTerm
		rf.votedFor = votedFor
		rf.log = log
		rf.X = X
		rf.mu.Unlock()
	}
}

// how many bytes in Raft's persisted log?
func (rf *Raft) PersistBytes() int {
	rf.mu.Lock()
	defer rf.mu.Unlock()
	return rf.persister.RaftStateSize()
}

// the service says it has created a snapshot that has
// all info up to and including index. this means the
// service no longer needs the log through (and including)
// that index. Raft should now trim its log as much as possible.
func (rf *Raft) Snapshot(index int, snapshot []byte) {
	// Your code here (3D).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	// 所有服务器各自更新
	// 如果只有 Leader 更新快照:
	// Follower 会撑爆内存：Follower 会一直留着所有旧日志，直到它也当选 Leader
	// 恢复极慢：如果 Follower 宕机重启，它必须从索引 1 开始重新重放（Replay）所有日志，这可能需要几小时，而有快照的话只需要几秒钟
	// snapshot 中包含部分当前 log
	if index > rf.X {
		rf.snapShot = snapshot
		// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
		tmp := make([]LogEntry, len(rf.log)-index+rf.X)
		copy(tmp, rf.log[index-rf.X:])
		// index 0 是 Dummy Entry
		rf.log = tmp
		rf.X = index
		rf.persist()
		if rf.commitIndex < rf.X {
			rf.commitIndex = rf.X
		}
		if rf.lastApplied < rf.X {
			rf.lastApplied = rf.X
		}
		DPrintf("Snapshot: server %d index %d", rf.me, index)
	}
}

// example RequestVote RPC arguments structure.
// field names must start with capital letters!
type RequestVoteArgs struct {
	// Your data here (3A, 3B).
	// candidate’s term
	Term int
	// candidate requesting vote
	CandidateId int
	// index of candidate’s last log entry
	LastLogIndex int
	// term of candidate’s last log entry
	LastLogTerm int
}

// example RequestVote RPC reply structure.
// field names must start with capital letters!
type RequestVoteReply struct {
	// Your data here (3A).
	// currentTerm, for candidate to update itself
	Term int
	// true means candidate received vote
	VoteGranted bool
}

// example RequestVote RPC handler.
func (rf *Raft) RequestVote(args *RequestVoteArgs, reply *RequestVoteReply) {
	// Your code here (3A, 3B).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	// DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	// 任期检查（门槛检查）
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
		return
	} else if args.Term > rf.currentTerm {
		// 遇到 Term 比自己大的，转变为 Follower
		rf.votedFor = -1
		// rf.persist()
		rf.currentTerm = args.Term
		// rf.persist()	// 最后统一persist
		rf.state = 2
	}
	// 投票资格检查（槽位检查）
	if rf.state == 2 && (rf.votedFor == -1 || rf.votedFor == args.CandidateId) {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1+rf.X <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			// rf.persist()	// 最后统一persist
			// DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
			rf.lastHeartbeat = time.Now()
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}
	rf.persist()
}

// example code to send a RequestVote RPC to a server.
// server is the index of the target server in rf.peers[].
// expects RPC arguments in args.
// fills in *reply with RPC reply, so caller should
// pass &reply.
// the types of the args and reply passed to Call() must be
// the same as the types of the arguments declared in the
// handler function (including whether they are pointers).
//
// The labrpc package simulates a lossy network, in which servers
// may be unreachable, and in which requests and replies may be lost.
// Call() sends a request and waits for a reply. If a reply arrives
// within a timeout interval, Call() returns true; otherwise
// Call() returns false. Thus Call() may not return for a while.
// A false return can be caused by a dead server, a live server that
// can't be reached, a lost request, or a lost reply.
//
// Call() is guaranteed to return (perhaps after a delay) *except* if the
// handler function on the server side does not return.  Thus there
// is no need to implement your own timeouts around Call().
//
// look at the comments in ../labrpc/labrpc.go for more details.
//
// if you're having trouble getting RPC to work, check that you've
// capitalized all field names in structs passed over RPC, and
// that the caller passes the address of the reply struct with &, not
// the struct itself.
func (rf *Raft) sendRequestVote(server int, args *RequestVoteArgs, reply *RequestVoteReply) bool {
	ok := rf.peers[server].Call("Raft.RequestVote", args, reply)
	return ok
}

type AppendEntriesArgs struct {
	// leader’s term
	Term int
	// index of log entry immediately preceding new ones
	PrevLogIndex int
	// term of prevLogIndex entry
	PreLogTerm int
	// log entries to store (empty for heartbeat; may send more than one for efficiency)
	Entries []LogEntry
	// leader’s commitIndex
	LeaderCommit int
}

type AppendEntriesReply struct {
	// currentTerm, for leader to update itself
	Term int
	// true if follower contained entry matching prevLogIndex and prevLogTerm
	Success bool
	// 优化
	// If desired, the protocol can be optimized to reduce the number of rejected AppendEntries RPCs. For example, when rejecting an AppendEntries request, the follower can include the term of the conflicting entry and the first index it stores for that term. With this information, the leader can decrement nextIndex to bypass all of the conflicting entries in that term; one AppendEntries RPC will be required for each term with conflicting entries, rather than one RPC per entry. In practice, we doubt this optimization is necessary, since failures happen infrequently and it is unlikely that there will be many inconsistent entries.
	// 冲突条目的术语及其为该术语存储的第一个索引
	ConflictingEntryTerm int
	FirstIndex           int
}

func (rf *Raft) AppendEntries(args *AppendEntriesArgs, reply *AppendEntriesReply) {
	rf.mu.Lock()
	defer rf.mu.Unlock()
	// DPrintf("LeaderId %d   server %d term %d   args.Term %d", args.LeaderId, rf.me, rf.currentTerm, args.Term)
	// 任期（Term）检查
	if args.Term < rf.currentTerm {
		// Reply false if term < currentTerm
		// 当前服务器 Term 更大, 返回 Term
		reply.Success = false
		reply.Term = rf.currentTerm
		return
	} else if args.Term >= rf.currentTerm {
		// 只有在 Term 合法时，才承认这是合法的 Leader 并重置定时器
		// 更新任期并确保自己转为 Follower
		rf.lastHeartbeat = time.Now()
		rf.state = 2
		// Raft 规定 votedFor 只有在任期增加（Term Increase）时才能重置为 -1
		if args.Term > rf.currentTerm {
			rf.votedFor = -1
			rf.currentTerm = args.Term
			rf.persist()
		}
	}
	// 日志一致性检查
	if args.PrevLogIndex >= len(rf.log)+rf.X || (args.PrevLogIndex < len(rf.log)+rf.X && args.PrevLogIndex-rf.X > 0 && rf.log[args.PrevLogIndex-rf.X].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log)+rf.X {
			// 回退一个 Term
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex-rf.X].Term
			idx := args.PrevLogIndex
			// 必须增加 idx > 0 的判断，防止越界到 0 甚至 -1
			for idx-rf.X > 0 && rf.log[idx-rf.X].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			// 回退到当前 server log 末尾
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log) + rf.X
		}
		// DPrintf("reply.ConflictingEntryTerm %d   reply.FirstIndex %d	len(rf.log) %d", reply.ConflictingEntryTerm, reply.FirstIndex, len(rf.log))
		return
	}
	// 解决冲突, 追加新日志
	// if args.Entries != nil {
	// 	DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
	// 	DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex-rf.X].Term, args.PreLogTerm)
	// }
	reply.Success = true
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	// 追加 log
	modified := false
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log)+rf.X && index+args.PrevLogIndex+1-rf.X > 0 && rf.log[index+args.PrevLogIndex+1-rf.X].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1-rf.X] // 发现冲突，截断
			modified = true
		}
		if index+args.PrevLogIndex+1 >= len(rf.log)+rf.X {
			rf.log = append(rf.log, entry)
			modified = true
		}
	}
	// 追加完日志后统一写入磁盘, 防止拖慢 Follower 的响应速度，导致 Leader 认为 Follower 掉线，从而引发不必要的选举和超时失败
	if modified {
		rf.persist()
	}
	// 更新提交索引
	// If leaderCommit > commitIndex, set commitIndex = min(leaderCommit, index of last new entry)
	if args.LeaderCommit > rf.commitIndex {
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)+rf.X-1)
		// 唤醒 serverTask, 应用 log
		rf.applyCond.Broadcast()
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
	return ok
}

type InstallSnapshotArgs struct {
	// leader’s term
	Term int
	// the snapshot replaces all entries up through and including this index
	LastIncludeIndex int
	// term of lastIncludedIndex
	LastIncludedTerm int
	// raw bytes of the snapshot
	Data []byte
}

type InstallSnapshotReply struct {
	// currentTerm, for leader to update itself
	Term int
}

func (rf *Raft) InstallSnapshot(args *InstallSnapshotArgs, reply *InstallSnapshotReply) {
	rf.mu.Lock()
	// 任期（Term）检查
	if args.Term < rf.currentTerm {
		// Reply immediately if term < currentTerm
		// 当前服务器 Term 更大, 返回 Term
		reply.Term = rf.currentTerm
		rf.mu.Unlock()
		return
	} else if args.Term >= rf.currentTerm {
		// 只有在 Term 合法时，才承认这是合法的 Leader 并重置定时器
		// 更新任期并确保自己转为 Follower
		rf.lastHeartbeat = time.Now()
		rf.state = 2
		// Raft 规定 votedFor 只有在任期增加（Term Increase）时才能重置为 -1
		if args.Term > rf.currentTerm {
			rf.votedFor = -1
			rf.currentTerm = args.Term
			// rf.persist()	// 最后统一persist
		}
		reply.Term = rf.currentTerm
	}
	// 过时的 snapshot
	if args.LastIncludeIndex <= rf.X {
		rf.persist()
		rf.mu.Unlock()
		return
	}
	// Write data into snapshot file
	// Save snapshot file, discard any existing or partial snapshot with a smaller index
	rf.snapShot = args.Data
	rf.lastApplied = max(rf.lastApplied, args.LastIncludeIndex)
	rf.commitIndex = max(rf.commitIndex, args.LastIncludeIndex)
	// rf.persist()	// 最后统一persist
	DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
	// If existing log entry has same index and term as snapshot’s last included entry, retain log entries following it and reply
	for idx := 0; idx < len(rf.log); idx++ {
		if idx+rf.X == args.LastIncludeIndex && rf.log[idx].Term == args.LastIncludedTerm {
			rf.X = rf.X + idx
			// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
			tmp := make([]LogEntry, len(rf.log)-idx+1)
			// index 0 是 Dummy Entry
			copy(tmp, rf.log[idx:])
			rf.log = tmp
			rf.persist()
			// When a follower's Raft code receives an InstallSnapshot RPC, it can use the applyCh to send the snapshot to the service in an ApplyMsg. The ApplyMsg struct definition in raftapi/raftapi.go already contains the fields you will need (and which the tester expects). Take care that these snapshots only advance the service's state, and don't cause it to move backwards
			// 构造一个特殊的 ApplyMsg
			msg := raftapi.ApplyMsg{
				SnapshotValid: true,                  // 告诉测试框架：这是一个快照，不是普通日志
				Snapshot:      args.Data,             // 这里的 Data 是 Leader 发来的快照原始字节
				SnapshotIndex: args.LastIncludeIndex, // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
				SnapshotTerm:  args.LastIncludedTerm,
			}
			rf.mu.Unlock()
			rf.applyCh <- msg
			return
		}
	}
	// Discard the entire log
	rf.X = args.LastIncludeIndex
	// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
	tmp := make([]LogEntry, 1)
	// index 0 是 Dummy Entry
	copy(tmp, rf.log[len(rf.log)-1:])
	rf.log = tmp
	rf.persist()
	// When a follower's Raft code receives an InstallSnapshot RPC, it can use the applyCh to send the snapshot to the service in an ApplyMsg. The ApplyMsg struct definition in raftapi/raftapi.go already contains the fields you will need (and which the tester expects). Take care that these snapshots only advance the service's state, and don't cause it to move backwards
	// 构造一个特殊的 ApplyMsg
	msg := raftapi.ApplyMsg{
		SnapshotValid: true,                  // 告诉测试框架：这是一个快照，不是普通日志
		Snapshot:      args.Data,             // 这里的 Data 是 Leader 发来的快照原始字节
		SnapshotIndex: args.LastIncludeIndex, // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
		SnapshotTerm:  args.LastIncludedTerm,
	}
	rf.mu.Unlock()
	rf.applyCh <- msg
}

func (rf *Raft) sendInstallSnapshot(server int, args *InstallSnapshotArgs, reply *InstallSnapshotReply) bool {
	ok := rf.peers[server].Call("Raft.InstallSnapshot", args, reply)
	return ok
}

// the service using Raft (e.g. a k/v server) wants to start
// agreement on the next command to be appended to Raft's log. if this
// server isn't the leader, returns false. otherwise start the
// agreement and return immediately. there is no guarantee that this
// command will ever be committed to the Raft log, since the leader
// may fail or lose an election.
//
// the first return value is the index that the command will appear at
// if it's ever committed. the second return value is the current
// term. the third return value is true if this server believes it is
// the leader.
func (rf *Raft) Start(command interface{}) (int, int, bool) {
	index := -1
	term := -1
	isLeader := true

	// Your code here (3B).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	isLeader = (rf.state == 0)
	term = rf.currentTerm
	// 如果是 Leader, 将 command 加入 log, 在 serverTask 将 command 复制给其他 server
	if isLeader == true {
		entry := LogEntry{
			Command: command,
			Term:    rf.currentTerm,
		}
		rf.log = append(rf.log, entry)
		rf.persist()
		// 同步更新自己的 matchIndex
		rf.matchIndex[rf.me] = len(rf.log) + rf.X - 1
		index = len(rf.log) + rf.X - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d X %d", rf.currentTerm, rf.me, command, index, rf.X)
		// 创建协程并发处理 Replicate log，不等待返回, 否则新指令进来后，要等 leaderTask 下一次 100~150ms 的轮询
		for idx := range rf.peers {
			if idx == rf.me {
				continue
			}
			if rf.X >= rf.nextIndex[idx] {
				// InstallSnapshot
				args := new(InstallSnapshotArgs)
				args.Data = rf.snapShot
				args.LastIncludeIndex = rf.X
				args.LastIncludedTerm = rf.log[0].Term
				args.Term = rf.currentTerm
				go func(target int) {
					reply := new(InstallSnapshotReply)
					ok := rf.sendInstallSnapshot(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 RPC 响应处理里写死循环重试。下一次循环会自动根据更新后的 nextIndex 带上正确的快照或日志去重试
					if ok == true {
						// 防止处理由于网络延迟导致的过期 RPC 响应
						if rf.currentTerm != args.Term {
							return
						}
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.state = 2
							rf.votedFor = -1
							// rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else {
							// install snapshot 成功, 更新 nextIndex 和 matchIndex
							// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
							newMatchIndex := rf.X
							newNextIndex := newMatchIndex + 1

							if newMatchIndex > rf.matchIndex[target] {
								rf.matchIndex[target] = newMatchIndex
								rf.nextIndex[target] = newNextIndex
							}
							return
						}
					}
				}(idx)
			} else {
				// AppendEntries
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex-rf.X].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if rf.X+len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log)+rf.X; jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx-rf.X])
					}
				}
				go func(target int) {
					reply := new(AppendEntriesReply)
					ok := rf.sendAppendEntries(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
					if ok == true {
						// 防止处理由于网络延迟导致的过期 RPC 响应
						if rf.currentTerm != args.Term {
							return
						}
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.state = 2
							rf.votedFor = -1
							// rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else if reply.Success == false && rf.currentTerm == reply.Term { // 改成 == 同一个 Term
							if reply.ConflictingEntryTerm == -1 {
								rf.nextIndex[target] = reply.FirstIndex
							} else {
								flag := false
								for idx := len(rf.log) - 1; idx >= 0; idx-- {
									if rf.log[idx].Term == reply.ConflictingEntryTerm {
										rf.nextIndex[target] = rf.X + idx + 1
										flag = true
										break
									}
								}
								if flag == false {
									rf.nextIndex[target] = reply.FirstIndex
								}
							}
							// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
							if rf.nextIndex[target] < 1 {
								rf.nextIndex[target] = 1
							}
							// log.Printf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
							// DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
						} else if reply.Success == true {
							// replicate log 成功, 更新 nextIndex 和 matchIndex
							// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
							// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
							// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
							// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
							newMatchIndex := args.PrevLogIndex + len(args.Entries)
							newNextIndex := newMatchIndex + 1

							if newMatchIndex > rf.matchIndex[target] {
								rf.matchIndex[target] = newMatchIndex
								rf.nextIndex[target] = newNextIndex
							}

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
							// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
							return
						}
					}
				}(idx)
			}

		}
	}
	// DPrintf("Start Follower %d Command %d", rf.me, command)
	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.

		// pause for a random amount of time between 50 and 350
		// milliseconds.
		// 暂停 300 到 600 ms, 等待超时
		ms := 300 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)

		rf.mu.Lock()
		// 醒来后，检查自己是不是 Leader
		if rf.state != 0 { // 只要不是 Leader 就需要检查超时
			// 检查过去这段时间内，是否收到过合法的心跳或投过票
			if time.Since(rf.lastHeartbeat) >= time.Duration(ms)*time.Millisecond {
				// 确实超时了，变身 Candidate 发起选举
				rf.currentTerm += 1
				rf.votedFor = rf.me // 投给自己
				rf.persist()
				rf.state = 1
				rf.lastHeartbeat = time.Now() // 重置自己的计时器
				// 触发 RequestVote RPC 的逻辑...
				// 统计获得票数
				count := 1
				DPrintf("Term %d server %d election", rf.currentTerm, rf.me)
				args := new(RequestVoteArgs)
				args.Term = rf.currentTerm
				args.CandidateId = rf.me
				args.LastLogIndex = len(rf.log) + rf.X - 1
				args.LastLogTerm = rf.log[len(rf.log)-1].Term
				for idx := range rf.peers {
					if idx == rf.me {
						continue
					}
					// 创建协程并发处理投票，不等待返回
					go func(target int) {
						reply := new(RequestVoteReply)
						ok := rf.sendRequestVote(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						if ok == true {
							// 如果当前的 Term 已经变了，说明这个回复是旧选举的，直接丢弃！
							if rf.currentTerm != args.Term {
								return
							}
							if reply.VoteGranted == true {
								// 获得投票
								count++
								// DPrintf("%d", rf.votedFor)
								// 如果当前还是 Candidate, 且获得大多数投票，则成为领导者
								if rf.state == 1 && count > len(rf.peers)/2 {
									DPrintf("Term %d server %d Leader", rf.currentTerm, rf.me)
									rf.state = 0
									// 更新 nextIndex 和 matchIndex
									for idx := range rf.peers {
										rf.nextIndex[idx] = len(rf.log) + rf.X
										rf.matchIndex[idx] = 0
									}
									// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
									rf.matchIndex[rf.me] = len(rf.log) + rf.X - 1
								}
							} else if rf.currentTerm < reply.Term {
								// 发现 Term 比自己更大的，转变为 Follower
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								// DPrintf("server %d become Follower", rf.me)
								rf.currentTerm = reply.Term
								// rf.persist()
								rf.votedFor = -1
								rf.persist()
								rf.state = 2
							}
						}
					}(idx)
				}
			}
		}
		rf.mu.Unlock()
	}
}

func (rf *Raft) leaderTask() {
	for true {
		rf.mu.Lock()
		// 领导者
		// Leader Task
		if rf.state == 0 {
			// DPrintf("hearbeat server %d", rf.me)

			// 创建协程并发处理 Leader Task，不等待返回
			for idx := range rf.peers {
				if idx == rf.me {
					continue
				}
				if rf.X >= rf.nextIndex[idx] {
					// InstallSnapshot
					args := new(InstallSnapshotArgs)
					args.Data = rf.snapShot
					args.LastIncludeIndex = rf.X
					args.LastIncludedTerm = rf.log[0].Term
					args.Term = rf.currentTerm
					go func(target int) {
						reply := new(InstallSnapshotReply)
						ok := rf.sendInstallSnapshot(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						// 不要在 RPC 响应处理里写死循环重试。下一次循环会自动根据更新后的 nextIndex 带上正确的快照或日志去重试
						if ok == true {
							// 防止处理由于网络延迟导致的过期 RPC 响应
							if rf.currentTerm != args.Term {
								return
							}
							// 发现 Term 比自己更大的，转变为 Follower
							if rf.currentTerm < reply.Term {
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								rf.state = 2
								rf.votedFor = -1
								// rf.persist()
								rf.currentTerm = reply.Term
								rf.persist()
								return
							} else {
								// install snapshot 成功, 更新 nextIndex 和 matchIndex
								// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
								newMatchIndex := rf.X
								newNextIndex := newMatchIndex + 1

								if newMatchIndex > rf.matchIndex[target] {
									rf.matchIndex[target] = newMatchIndex
									rf.nextIndex[target] = newNextIndex
								}
								return
							}
						}
					}(idx)
				} else {
					// AppendEntries
					args := new(AppendEntriesArgs)
					args.Term = rf.currentTerm
					args.LeaderCommit = rf.commitIndex
					args.PrevLogIndex = rf.nextIndex[idx] - 1
					args.PreLogTerm = rf.log[args.PrevLogIndex-rf.X].Term
					// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
					if rf.X+len(rf.log)-1 >= rf.nextIndex[idx] {
						// Follower 的 log 和自己不符合，发送 Leader 的 log
						for jdx := rf.nextIndex[idx]; jdx < len(rf.log)+rf.X; jdx++ {
							args.Entries = append(args.Entries, rf.log[jdx-rf.X])
						}
					}
					go func(target int) {
						reply := new(AppendEntriesReply)
						ok := rf.sendAppendEntries(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
						if ok == true {
							// 防止处理由于网络延迟导致的过期 RPC 响应
							if rf.currentTerm != args.Term {
								return
							}
							// 发现 Term 比自己更大的，转变为 Follower
							if rf.currentTerm < reply.Term {
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								rf.state = 2
								rf.votedFor = -1
								// rf.persist()
								rf.currentTerm = reply.Term
								rf.persist()
								return
							} else if reply.Success == false && rf.currentTerm == reply.Term { // 改成 == 同一个 Term
								if reply.ConflictingEntryTerm == -1 {
									rf.nextIndex[target] = reply.FirstIndex
								} else {
									flag := false
									for idx := len(rf.log) - 1; idx >= 0; idx-- {
										if rf.log[idx].Term == reply.ConflictingEntryTerm {
											rf.nextIndex[target] = rf.X + idx + 1
											flag = true
											break
										}
									}
									if flag == false {
										rf.nextIndex[target] = reply.FirstIndex
									}
								}
								// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
								if rf.nextIndex[target] < 1 {
									rf.nextIndex[target] = 1
								}
								// log.Printf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
								// DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
							} else if reply.Success == true {
								// replicate log 成功, 更新 nextIndex 和 matchIndex
								// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
								// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
								// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
								// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
								newMatchIndex := args.PrevLogIndex + len(args.Entries)
								newNextIndex := newMatchIndex + 1

								if newMatchIndex > rf.matchIndex[target] {
									rf.matchIndex[target] = newMatchIndex
									rf.nextIndex[target] = newNextIndex
								}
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
								// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				}

			}
		}
		rf.mu.Unlock()
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次, 则 serverTask 100~150 ms 执行一次
		// 暂停 100~150 ms, 等待超时
		ms := 100 + (rand.Int63() % 50)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) serverTask() {
	for true {
		rf.mu.Lock()
		// 如果没有新日志需要 apply，就一直休眠，不消耗 CPU
		for rf.commitIndex <= rf.lastApplied {
			rf.applyCond.Wait() // 会自动释放锁并阻塞
		}
		// All Servers:
		// If commitIndex > lastApplied: increment lastApplied, apply log[lastApplied] to state machine
		// 所有服务器发现已经提交但是未应用 log 应用
		msgs := []raftapi.ApplyMsg{}
		for rf.commitIndex > rf.lastApplied {
			rf.lastApplied++
			var msg raftapi.ApplyMsg
			msg.CommandValid = true
			// 只放 Command
			msg.Command = rf.log[rf.lastApplied-rf.X].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied-rf.X].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			rf.applyCh <- msg
		}
		// 暂停 10 ms, 等待超时
		// ms := 10
		// time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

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
	rf.snapShot = persister.ReadSnapshot()

	// DPrintf("server %d readPersist", rf.me)
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())
	// DPrintf("server %d readPersist finihed", rf.me)

	// 根据恢复后的日志长度初始化 nextIndex
	// 统一初始化所有 server nextIndex 和 matchIndex, 当选 Leader 时只需更新值
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log) + rf.X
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

```go
// server.go
package kvraft

import (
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
	return nil
}

func (kv *KVServer) Restore(data []byte) {
	// Your code here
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

	kv := &KVServer{me: me}

	kv.rsm = rsm.MakeRSM(servers, me, persister, maxraftstate, kv)
	// You may need initialization code here.
	kv.kvMap = make(map[string]Value)
	return []any{kv, kv.rsm.Raft()}
}

func NewServer(tc *tester.TesterClnt, ends []*labrpc.ClientEnd, grp tester.Tgid, srv int, persister *tester.Persister) []any {
	return StartKVServer(ends, Gid, srv, persister, tester.MaxRaftState)
}

```

```go
// client.go
package kvraft

import (
	"6.5840/kvsrv1/rpc"
	kvtest "6.5840/kvtest1"
	tester "6.5840/tester1"
)

type Clerk struct {
	clnt    *tester.Clnt
	servers []string
	leader  int // last successful leader (index into servers[])
	// You can add to this struct.
}

func MakeClerk(clnt *tester.Clnt, servers []string) kvtest.IKVClerk {
	ck := &Clerk{clnt: clnt, servers: servers}
	// You'll have to add code here.
	return ck
}

func (ck *Clerk) Leader() int {
	return ck.leader
}

// Get fetches the current value and version for a key.  It returns
// ErrNoKey if the key does not exist. It keeps trying forever in the
// face of all other errors.
//
// You can send an RPC to server i with code like this:
// ok := ck.clnt.Call(ck.servers[i], "KVServer.Get", &args, &reply)
//
// The types of args and reply (including whether they are pointers)
// must match the declared types of the RPC handler function's
// arguments. Additionally, reply must be passed as a pointer.
func (ck *Clerk) Get(key string) (string, rpc.Tversion, rpc.Err) {

	// You will have to modify this function.
	var args rpc.GetArgs
	args.Key = key
	for {
		var reply rpc.GetReply
		// log.Printf("client get server %d key %s", ck.leader, key)
		ok := ck.clnt.Call(ck.servers[ck.leader], "KVServer.Get", &args, &reply)
		if !ok || reply.Err == rpc.ErrWrongLeader {
			// send to a different kvserver
			ck.leader += 1
			if ck.leader >= len(ck.servers) {
				ck.leader -= len(ck.servers)
			}
			continue
		}
		if reply.Err == rpc.ErrNoKey {
			break
		} else if reply.Err == rpc.OK {
			return reply.Value, reply.Version, reply.Err
		}
	}
	// return "", 0, ""
	return "", 0, rpc.ErrNoKey
}

// Put updates key with value only if the version in the
// request matches the version of the key at the server.  If the
// versions numbers don't match, the server should return
// ErrVersion.  If Put receives an ErrVersion on its first RPC, Put
// should return ErrVersion, since the Put was definitely not
// performed at the server. If the server returns ErrVersion on a
// resend RPC, then Put must return ErrMaybe to the application, since
// its earlier RPC might have been processed by the server successfully
// but the response was lost, and the the Clerk doesn't know if
// the Put was performed or not.
//
// You can send an RPC to server i with code like this:
// ok := ck.clnt.Call(ck.servers[i], "KVServer.Put", &args, &reply)
//
// The types of args and reply (including whether they are pointers)
// must match the declared types of the RPC handler function's
// arguments. Additionally, reply must be passed as a pointer.
func (ck *Clerk) Put(key string, value string, version rpc.Tversion) rpc.Err {
	// You will have to modify this function.
	args := rpc.PutArgs{
		Key:     key,
		Value:   value,
		Version: version,
	}
	first := true
	for {
		var reply rpc.PutReply
		// log.Printf("client put server %d key %s value %s version %d", ck.leader, key, value, version)
		ok := ck.clnt.Call(ck.servers[ck.leader], "KVServer.Put", &args, &reply)
		if !ok || reply.Err == rpc.ErrWrongLeader {
			first = false
			// send to a different kvserver
			ck.leader += 1
			if ck.leader >= len(ck.servers) {
				ck.leader -= len(ck.servers)
			}
			continue
		}

		if reply.Err == rpc.OK {
			return rpc.OK
		}
		if reply.Err == rpc.ErrVersion {
			if first {
				return rpc.ErrVersion
			} else {
				return rpc.ErrMaybe
			}
		}
		return reply.Err
	}
	// return ""
}

```

```go
// rsm.go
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

	// 移除 for true 死循环，只等一次！
	// 500ms 对于局域网 RPC 来说已经非常长了
	select {
	case res := <-ch:
		if res.op.Me == op.Me && res.op.Id == op.Id {
			return rpc.OK, res.reply
		}
		return rpc.ErrWrongLeader, nil

	case <-time.After(500 * time.Millisecond):
		// 超时说明当前节点遭遇了网络分区（假死 Leader）或日志被后续 Leader 覆盖。
		// 果断清理通道并让 Client 重试，绝对不要死循环检查 isleader 导致测试卡死。
		rsm.mu.Lock()
		delete(rsm.notifyChans, idx)
		rsm.mu.Unlock()
		return rpc.ErrWrongLeader, nil
	}
}

func (rsm *RSM) Reader() {
	for true {
		msg := <-rsm.applyCh
		if msg.CommandValid == true {
			// log.Printf("server %d msg Op %d index %d", rsm.me, msg.Command, msg.CommandIndex)
			op := msg.Command.(Op)
			result := rsm.sm.DoOp(op.Req) // 传入 Req 而不是 Op
			// log.Printf("server %d result %s", rsm.me, result)
			rsm.mu.Lock()
			ch, ok := rsm.notifyChans[msg.CommandIndex]
			if ok {
				ch <- applyResult{op: op, reply: result}
				delete(rsm.notifyChans, msg.CommandIndex) // 发送完毕即清理
			}
			rsm.mu.Unlock()
		}

	}
}

```

```go
// porcupine.go
package kvtest

import (
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/anishathalye/porcupine"

	"6.5840/kvsrv1/rpc"
	models "6.5840/models1"
	tester "6.5840/tester1"
)

const linearizabilityCheckTimeout = 1 * time.Second

type OpLog struct {
	operations []porcupine.Operation
	sync.Mutex
}

func (log *OpLog) Len() int {
	log.Lock()
	defer log.Unlock()
	return len(log.operations)
}

func (log *OpLog) Append(op porcupine.Operation) {
	log.Lock()
	defer log.Unlock()
	log.operations = append(log.operations, op)
}

func (log *OpLog) Read() []porcupine.Operation {
	log.Lock()
	defer log.Unlock()
	ops := make([]porcupine.Operation, len(log.operations))
	copy(ops, log.operations)
	return ops
}

// to make sure timestamps use the monotonic clock, instead of computing
// absolute timestamps with `time.Now().UnixNano()` (which uses the wall
// clock), we measure time relative to `t0` using `time.Since(t0)`, which uses
// the monotonic clock
// var t0 = time.Unix(0, 0)
var t0 = time.Now()

func Get(cfg *tester.Config, ck IKVClerk, key string, log *OpLog, cli int) (string, rpc.Tversion, rpc.Err) {
	start := int64(time.Since(t0))
	val, ver, err := ck.Get(key)
	end := int64(time.Since(t0))
	cfg.OpInc()
	if log != nil {
		log.Append(porcupine.Operation{
			Input:    models.KvInput{Op: 0, Key: key},
			Output:   models.KvOutput{Value: val, Version: uint64(ver), Err: string(err)},
			Call:     start,
			Return:   end,
			ClientId: cli,
		})
	}
	return val, ver, err
}

func Put(cfg *tester.Config, ck IKVClerk, key string, value string, version rpc.Tversion, log *OpLog, cli int) rpc.Err {
	start := int64(time.Since(t0))
	err := ck.Put(key, value, version)
	end := int64(time.Since(t0))
	cfg.OpInc()
	if log != nil {
		log.Append(porcupine.Operation{
			Input:    models.KvInput{Op: 1, Key: key, Value: value, Version: uint64(version)},
			Output:   models.KvOutput{Err: string(err)},
			Call:     start,
			Return:   end,
			ClientId: cli,
		})
	}
	return err
}

// Checks that the log of Clerk.Put's and Clerk.Get's is linearizable (see
// linearizability-faq.txt)
func checkPorcupine(t *testing.T, opLog *OpLog, nsec time.Duration) {
	enabled := os.Getenv("VIS_ENABLE")
	fpath := os.Getenv("VIS_FILE")
	res, info := porcupine.CheckOperationsVerbose(models.KvModel, opLog.Read(), nsec)
	if res == porcupine.Illegal {
		var file *os.File
		var err error
		if fpath == "" {
			// Save the vis file in a temporary file.
			file, err = os.CreateTemp("", "porcupine-*.html")
		} else {
			file, err = os.OpenFile(fpath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0644)
		}
		if err != nil {
			fmt.Printf("info: failed to open visualization file %s (%v)\n", fpath, err)
		} else if enabled != "never" {
			// Don't produce visualization file if VIS_ENABLE is set to "never".
			annotations := tester.FinalizeAnnotations("test failed")
			info.AddAnnotations(annotations)
			err = porcupine.Visualize(models.KvModel, info, file)
			if err != nil {
				fmt.Printf("info: failed to write history visualization to %s\n", file.Name())
			} else {
				fmt.Printf("info: wrote history visualization to %s\n", file.Name())
			}
		}
		t.Fatal("history is not linearizable")
	} else if res == porcupine.Unknown {
		fmt.Println("info: linearizability check timed out, assuming history is ok")
	}

	// The result is either legal or unknown.
	if enabled == "always" && tester.GetAnnotationFinalized() {
		var file *os.File
		var err error
		if fpath == "" {
			// Save the vis file in a temporary file.
			file, err = os.CreateTemp("", "porcupine-*.html")
		} else {
			file, err = os.OpenFile(fpath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0644)
		}
		if err != nil {
			fmt.Printf("info: failed to open visualization file %s (%v)\n", fpath, err)
			return
		}
		annotations := tester.FinalizeAnnotations("test passed")
		info.AddAnnotations(annotations)
		err = porcupine.Visualize(models.KvModel, info, file)
		if err != nil {
			fmt.Printf("info: failed to write history visualization to %s\n", file.Name())
		} else {
			fmt.Printf("info: wrote history visualization to %s\n", file.Name())
		}
	}
}

// Porcupine
func (ts *Test) Get(ck IKVClerk, key string, cli int) (string, rpc.Tversion, rpc.Err) {
	start := int64(time.Since(t0))
	val, ver, err := ck.Get(key)
	end := int64(time.Since(t0))
	ts.OpInc()
	if ts.oplog != nil {
		ts.oplog.Append(porcupine.Operation{
			Input:    models.KvInput{Op: 0, Key: key},
			Output:   models.KvOutput{Value: val, Version: uint64(ver), Err: string(err)},
			Call:     start,
			Return:   end,
			ClientId: cli,
		})
	}
	return val, ver, err
}

// Porcupine
func (ts *Test) Put(ck IKVClerk, key string, value string, version rpc.Tversion, cli int) rpc.Err {
	start := int64(time.Since(t0))
	err := ck.Put(key, value, version)
	end := int64(time.Since(t0))
	if ts.oplog != nil {
		ts.oplog.Append(porcupine.Operation{
			Input:    models.KvInput{Op: 1, Key: key, Value: value, Version: uint64(version)},
			Output:   models.KvOutput{Err: string(err)},
			Call:     start,
			Return:   end,
			ClientId: cli,
		})
	}
	return err
}

func (ts *Test) CheckPorcupine() {
	ts.CheckPorcupineT(linearizabilityCheckTimeout)
}

func (ts *Test) CheckPorcupineT(nsec time.Duration) {
	// tester.RetrieveAnnotations() also clears the accumulated annotations so
	// that the vis file containing client operations (generated here) won't be
	// overridden by that without client operations (generated at cleanup time).
	checkPorcupine(ts.t, ts.oplog, nsec)
}

```

### 错误分析

**① labgob warning: Decoding into a non-default variable/field Err may not work ** 

```bash
labgob warning: Decoding into a non-default variable/field Err may not work
```

​	这个警告是 MIT 6.5840 提供的 labgob 工具特有的提醒，其核心目的是为了防止你踩到 Go 语言 encoding/gob 库的一个隐藏特性（或者说陷阱）  
​	当调用 Decode 函数尝试把数据解析到一个变量（比如 reply 结构体）时，如果这个变量已经有值了（即不是初始的“零值”），labgob 就会报这个警告  
​	报错逻辑：  
​		如果 gob 发现解码的数据流中某个字段是空的（默认值），它不会去覆盖你目标变量里的值，而是保持原样  

```go
// ❌ 错误示例
var reply PutAppendReply 
for {
    // 第一次调用：服务器返回 ErrNoKey，此时 reply.Err = "ErrNoKey"
    ok := ck.servers[i].Call("KVServer.PutAppend", &args, &reply)
    
    // 第二次重试（由于网络波动或换了服务器）：
    // 假设这次成功了，服务器返回的 Err 是空的（即 OK）
    // 但是 gob 发现新数据里的 Err 是空的，就不会修改 reply.Err
    // 结果：你的代码里 reply.Err 依然是上次残留的 "ErrNoKey"！
}
```

​	解决办法非常简单：永远确保在每次 Decode（或发起 RPC 调用）之前，使用一个全新的、干净的结构体变量  

```go
for {
    var reply PutAppendReply // 👈 每次循环都创建一个全新的、零值的变量
    ok := ck.servers[i].Call("KVServer.PutAppend", &args, &reply)
    if ok && reply.Err == OK {
        return
    }
    // ...
}
```

**② Operations completed too slowly 126.966967ms/op > 33.333333ms/op**  

**核心问题分析：**  

1. **`RSM.Submit` 导致了严重的性能瓶颈和幽灵阻塞 (Speed 测试失败的原因)：** 在 `Submit` 的 `select` 等待结果时**没有释放死锁**或使用全局轮询。更糟的是，`readerCh` 是个**无缓冲**通道，如果某个 Leader 降级或 `Submit` 因故提前退出，`Reader()` 协程在写入 `rsm.readerCh <- result` 时将**永久阻塞**。整个系统的日志应用将会彻底瘫痪  
2. **全局通道导致的脏读和强转 Panic (Porcupine Panic 的原因)：** 用同一个 `readerCh` 处理所有并发的 Client 请求。如果 Client A 正在等 Index=10，而通道正好吐出 Index=11 的结果，Client A 就吃掉了 Client B 的回复，并且由于返回类型不匹配 (`GetReply` 错拿成了 `PutReply` 或 `nil`)，导致外部的接口强转失败发生空指针 Panic  
3. **`KVServer.DoOp` 中的小 Bug：** 当进行 `Put` 时，如果 Key 不存在，但携带了非 0 的 Version，应该返回 `rpc.ErrVersion` 表示版本冲突，而不是 `rpc.ErrNoKey`  

```bash
$ make RUN="-run 4B" kvraft1
go build -race -o main/kvraft1d main/kvraft1d.go
cd kvraft1 && go test -v -race -run 4B
=== RUN   TestBasic4B
Test: one client (4B basic) (reliable network)...
  ... Passed --  time  3.6s #peers 5 #RPCs   293 #Ops   62
--- PASS: TestBasic4B (4.16s)
=== RUN   TestSpeed4B
Test: one client (4B speed) (reliable network)...
2026/05/06 13:30:24 dur 126.966967ms 33.333333ms
2026/05/06 13:30:24 19: 1
2026/05/06 13:30:24 20: 70
2026/05/06 13:30:24 21: 92
2026/05/06 13:30:24 22: 92
2026/05/06 13:30:24 23: 106
2026/05/06 13:30:24 24: 94
2026/05/06 13:30:24 25: 105
2026/05/06 13:30:24 26: 93
2026/05/06 13:30:24 27: 111
2026/05/06 13:30:24 28: 101
2026/05/06 13:30:24 29: 100
2026/05/06 13:30:24 30: 29
2026/05/06 13:30:24 31: 6
    kvraft_test.go:162: Operations completed too slowly 126.966967ms/op > 33.333333ms/op
info: wrote visualization to /tmp/porcupine-3213343271.html
--- FAIL: TestSpeed4B (127.72s)
=== RUN   TestConcurrent4B
Test: many clients (4B many clients) (reliable network)...
  ... Passed --  time  9.9s #peers 5 #RPCs   882 #Ops  246
--- PASS: TestConcurrent4B (10.51s)
=== RUN   TestUnreliable4B
Test: many clients (4B many clients) (unreliable network)...
info: wrote history visualization to /tmp/porcupine-2105807890.html
    porcupine.go:112: history is not linearizable
--- FAIL: TestUnreliable4B (5.63s)
=== RUN   TestOnePartition4B
Test: one client (4B progress in majority) (unreliable network)...
  ... Passed --  time  1.3s #peers 5 #RPCs   108 #Ops    4
Test: no progress in minority (4B) (unreliable network)...
  ... Passed --  time  1.2s #peers 5 #RPCs    99 #Ops    7
Test: completion after heal (4B) (unreliable network)...
  ... Passed --  time  1.2s #peers 5 #RPCs    71 #Ops    4
--- PASS: TestOnePartition4B (4.33s)
=== RUN   TestManyPartitionsOneClient4B
Test: partitions, one client (4B partitions, one client) (reliable network)...
  ... Passed --  time  2.3s #peers 5 #RPCs   183 #Ops   22
--- FAIL: TestManyPartitionsOneClient4B (2.85s)
panic: interface conversion: interface {} is nil, not models.KvInput [recovered, repanicked]

goroutine 19749 [running]:
testing.tRunner.func1.2({0x878820, 0xc00060ccc0})
        /usr/local/go/src/testing/testing.go:1974 +0x419
testing.tRunner.func1()
        /usr/local/go/src/testing/testing.go:1977 +0x67f
panic({0x878820?, 0xc00060ccc0?})
        /usr/local/go/src/runtime/panic.go:860 +0x13a
6.5840/models1.init.func4({0x0, 0x0}, {0x8a3060, 0xc00039de30})
        /home/zxc/6.5840/src/models1/kv.go:69 +0x4b3
github.com/anishathalye/porcupine.computeVisualizationData({0x8f1a80, 0x8f1a70, 0x8f1a88, 0x8f1a90, 0x8f1a78, 0x8f1a98, 0x8f1a60}, {{0xc0003daa38, 0x1, 0x1}, ...})
        /home/zxc/go/pkg/mod/github.com/anishathalye/porcupine@v1.0.3/visualization.go:157 +0x988
github.com/anishathalye/porcupine.Visualize({0x8f1a80, 0x0, 0x8f1a88, 0x8f1a90, 0x0, 0x8f1a98, 0x0}, {{0xc0003daa38, 0x1, 0x1}, ...}, ...)
        /home/zxc/go/pkg/mod/github.com/anishathalye/porcupine@v1.0.3/visualization.go:231 +0x125
6.5840/kvtest1.checkPorcupine(0xc00001cfc8, 0xc0004b0e00, 0x3b9aca00)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:105 +0xfcc
6.5840/kvtest1.(*Test).CheckPorcupineT(...)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:185
6.5840/kvtest1.(*Test).CheckPorcupine(...)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:178
6.5840/kvraft1.(*Test).GenericTest(0xc0004ee410)
        /home/zxc/6.5840/src/kvraft1/kvraft_test.go:70 +0x612
6.5840/kvraft1.TestManyPartitionsOneClient4B(0xc00001cfc8)
        /home/zxc/6.5840/src/kvraft1/kvraft_test.go:290 +0x90
testing.tRunner(0xc00001cfc8, 0x8f0ef0)
        /usr/local/go/src/testing/testing.go:2036 +0x21d
created by testing.(*T).Run in goroutine 1
        /usr/local/go/src/testing/testing.go:2101 +0xb13
exit status 2
FAIL    6.5840/kvraft1  155.225s
make: *** [Makefile:23: kvraft1] Error 1
```

```go
// client.go
package kvraft

import (
	"6.5840/kvsrv1/rpc"
	kvtest "6.5840/kvtest1"
	tester "6.5840/tester1"
)

type Clerk struct {
	clnt    *tester.Clnt
	servers []string
	leader  int // last successful leader (index into servers[])
	// You can add to this struct.
}

func MakeClerk(clnt *tester.Clnt, servers []string) kvtest.IKVClerk {
	ck := &Clerk{clnt: clnt, servers: servers}
	// You'll have to add code here.
	return ck
}

func (ck *Clerk) Leader() int {
	return ck.leader
}

// Get fetches the current value and version for a key.  It returns
// ErrNoKey if the key does not exist. It keeps trying forever in the
// face of all other errors.
//
// You can send an RPC to server i with code like this:
// ok := ck.clnt.Call(ck.servers[i], "KVServer.Get", &args, &reply)
//
// The types of args and reply (including whether they are pointers)
// must match the declared types of the RPC handler function's
// arguments. Additionally, reply must be passed as a pointer.
func (ck *Clerk) Get(key string) (string, rpc.Tversion, rpc.Err) {

	// You will have to modify this function.
	var args rpc.GetArgs
	args.Key = key
	for {
		var reply rpc.GetReply
		// log.Printf("client get server %d key %s", ck.leader, key)
		ok := ck.clnt.Call(ck.servers[ck.leader], "KVServer.Get", &args, &reply)
		if !ok || reply.Err == rpc.ErrWrongLeader {
			// send to a different kvserver
			ck.leader += 1
			if ck.leader >= len(ck.servers) {
				ck.leader -= len(ck.servers)
			}
			continue
		}
		if reply.Err == rpc.ErrNoKey {
			break
		} else if reply.Err == rpc.OK {
			return reply.Value, reply.Version, reply.Err
		}
	}
	// return "", 0, ""
	return "", 0, rpc.ErrNoKey
}

// Put updates key with value only if the version in the
// request matches the version of the key at the server.  If the
// versions numbers don't match, the server should return
// ErrVersion.  If Put receives an ErrVersion on its first RPC, Put
// should return ErrVersion, since the Put was definitely not
// performed at the server. If the server returns ErrVersion on a
// resend RPC, then Put must return ErrMaybe to the application, since
// its earlier RPC might have been processed by the server successfully
// but the response was lost, and the the Clerk doesn't know if
// the Put was performed or not.
//
// You can send an RPC to server i with code like this:
// ok := ck.clnt.Call(ck.servers[i], "KVServer.Put", &args, &reply)
//
// The types of args and reply (including whether they are pointers)
// must match the declared types of the RPC handler function's
// arguments. Additionally, reply must be passed as a pointer.
func (ck *Clerk) Put(key string, value string, version rpc.Tversion) rpc.Err {
	// You will have to modify this function.
	args := rpc.PutArgs{
		Key:     key,
		Value:   value,
		Version: version,
	}
	first := true
	for {
		var reply rpc.PutReply
		// log.Printf("client put server %d key %s value %s version %d", ck.leader, key, value, version)
		ok := ck.clnt.Call(ck.servers[ck.leader], "KVServer.Put", &args, &reply)
		if !ok || reply.Err == rpc.ErrWrongLeader {
			first = false
			// send to a different kvserver
			ck.leader += 1
			if ck.leader >= len(ck.servers) {
				ck.leader -= len(ck.servers)
			}
			continue
		}

		if reply.Err == rpc.OK {
			return rpc.OK
		}
		if reply.Err == rpc.ErrVersion {
			if first {
				return rpc.ErrVersion
			} else {
				return rpc.ErrMaybe
			}
		}
		return reply.Err
	}
	// return ""
}

```

```go
// server.go
package kvraft

import (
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
	op := req.(rsm.Op)
	req = op.Req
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
				rep.Err = rpc.ErrNoKey
			}
		}
		return rep
	default:
		log.Printf("req %s", req)
		log.Printf("server %d DoOp error", kv.me)
	}
	return nil
}

func (kv *KVServer) Snapshot() []byte {
	// Your code here
	return nil
}

func (kv *KVServer) Restore(data []byte) {
	// Your code here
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
	if !ok {
		log.Printf("Get rep.(rpc.GetReply) type casts error")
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
	if !ok {
		log.Printf("Put rep.(rpc.PutReply) type casts error")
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

	kv := &KVServer{me: me}

	kv.rsm = rsm.MakeRSM(servers, me, persister, maxraftstate, kv)
	// You may need initialization code here.
	kv.kvMap = make(map[string]Value)
	return []any{kv, kv.rsm.Raft()}
}

func NewServer(tc *tester.TesterClnt, ends []*labrpc.ClientEnd, grp tester.Tgid, srv int, persister *tester.Persister) []any {
	return StartKVServer(ends, Gid, srv, persister, tester.MaxRaftState)
}

```

```go
// rsm.go
package rsm

import (
	"sync"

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

type RSM struct {
	mu           sync.Mutex
	me           int
	rf           raftapi.Raft
	applyCh      chan raftapi.ApplyMsg
	maxraftstate int // snapshot if log grows this big
	sm           StateMachine
	// Your definitions here.
	id         int      // a unique identifier in Op structure
	readerCh   chan any // Leader 在 Reader 和 Submit 之间传递 Doop() 返回值
	ops        []Op     // 应用的指令
	replys     []any    // 应用指令的回复
	applyIndex chan int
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
		readerCh:     make(chan any),
		ops:          []Op{},
		replys:       []any{},
		applyIndex:   make(chan int),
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
	defer rsm.mu.Unlock()
	if len(rsm.ops) > 0 && rsm.ops[len(rsm.ops)-1].Req == req && len(rsm.replys) == len(rsm.ops) && rsm.replys[len(rsm.replys)-1] != nil {
		return rpc.OK, rsm.replys[len(rsm.replys)-1]
	}
	rsm.id += 1
	op := Op{Me: rsm.me, Id: rsm.id, Req: req}
	// make RUN="-run 4A" rsm1 使用
	// idx, term, isLeader := rsm.rf.Start(op.Req)

	// make RUN="-run 4B" kvraft1 使用
	idx, term, isLeader := rsm.rf.Start(op)
	if isLeader == true {
		for idx > len(rsm.ops) {
			rsm.ops = append(rsm.ops, op)
			rsm.replys = append(rsm.replys, nil)
		}
		if idx == len(rsm.ops) {
			rsm.ops = append(rsm.ops, op)
			rsm.replys = append(rsm.replys, nil)
		} else {
			rsm.ops[idx] = op
			rsm.replys[idx] = nil
		}
		for true {
			select {
			case result := <-rsm.readerCh:
				applyIdx := <-rsm.applyIndex
				rsm.replys[applyIdx] = result
				if applyIdx < idx {
					continue
				}
				return rpc.OK, result
			default:
				nowterm, isleader := rsm.rf.GetState()
				// detect that it has lost leadership, by noticing that Raft's term has changed or a different request has appeared at the index returned by Start()
				if isleader == false || term != nowterm || rsm.ops[idx] != op {
					return rpc.ErrWrongLeader, nil
				}
			}
		}
	}
	return rpc.ErrWrongLeader, nil // i'm dead, try another server.
}

func (rsm *RSM) Reader() {
	for true {
		msg := <-rsm.applyCh
		if msg.CommandValid == true {
			// log.Printf("server %d msg Op %d index %d", rsm.me, msg.Command, msg.CommandIndex)
			result := rsm.sm.DoOp(msg.Command)
			// log.Printf("server %d result %s", rsm.me, result)
			_, isleader := rsm.rf.GetState()
			if isleader == true {
				rsm.readerCh <- result
				rsm.applyIndex <- msg.CommandIndex
			} else {
				rsm.mu.Lock()
				if msg.CommandIndex < len(rsm.ops) {
					rsm.ops[msg.CommandIndex] = msg.Command.(Op)
					rsm.replys[msg.CommandIndex] = result
				} else {
					rsm.ops = append(rsm.ops, msg.Command.(Op))
					rsm.replys = append(rsm.replys, result)
				}
				rsm.mu.Unlock()
			}
		}

	}
}

```

**修复方案**  
	放弃全局的 `readerCh` 和 `ops` 数组缓存，改为**“每个日志索引一个单独的通知 Channel (Notify Channel)”**的经典模式  

1. **修改 `rsm.go`**  
   抛弃原来的结构，引入 `notifyChans` 进行精准的一对一事件通知，并且要加入 `time.After` 防止 Leader 断网假死  

   ```go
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
   
   	// 移除 for true 死循环，只等一次！
   	// 500ms 对于局域网 RPC 来说已经非常长了
   	select {
   	case res := <-ch:
   		if res.op.Me == op.Me && res.op.Id == op.Id {
   			return rpc.OK, res.reply
   		}
   		return rpc.ErrWrongLeader, nil
   
   	case <-time.After(500 * time.Millisecond):
   		// 超时说明当前节点遭遇了网络分区（假死 Leader）或日志被后续 Leader 覆盖。
   		// 果断清理通道并让 Client 重试，绝对不要死循环检查 isleader 导致测试卡死。
   		rsm.mu.Lock()
   		delete(rsm.notifyChans, idx)
   		rsm.mu.Unlock()
   		return rpc.ErrWrongLeader, nil
   	}
   }
   
   func (rsm *RSM) Reader() {
   	for true {
   		msg := <-rsm.applyCh
   		if msg.CommandValid == true {
   			// log.Printf("server %d msg Op %d index %d", rsm.me, msg.Command, msg.CommandIndex)
   			op := msg.Command.(Op)
   			result := rsm.sm.DoOp(op.Req) // 传入 Req 而不是 Op
   			// log.Printf("server %d result %s", rsm.me, result)
   			rsm.mu.Lock()
   			ch, ok := rsm.notifyChans[msg.CommandIndex]
   			if ok {
   				ch <- applyResult{op: op, reply: result}
   				delete(rsm.notifyChans, msg.CommandIndex) // 发送完毕即清理
   			}
   			rsm.mu.Unlock()
   		}
   
   	}
   }
   
   ```

2. **修改 `kvraft/server.go`**  
   修复 `DoOp` 中 Put 找不到 Key 时的错误码逻辑，并且增加一层基础的类型断言防护，彻底防备 `rep.(rpc.GetReply)` 引起的强转 Panic，DoOp 中直接传入 req 而不是 Op  

   ```go
   package kvraft
   
   import (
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
   	return nil
   }
   
   func (kv *KVServer) Restore(data []byte) {
   	// Your code here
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
   
   	kv := &KVServer{me: me}
   
   	kv.rsm = rsm.MakeRSM(servers, me, persister, maxraftstate, kv)
   	// You may need initialization code here.
   	kv.kvMap = make(map[string]Value)
   	return []any{kv, kv.rsm.Raft()}
   }
   
   func NewServer(tc *tester.TesterClnt, ends []*labrpc.ClientEnd, grp tester.Tgid, srv int, persister *tester.Persister) []any {
   	return StartKVServer(ends, Gid, srv, persister, tester.MaxRaftState)
   }
   
   ```

修改之后还是报错超时，偶尔出现 panic: interface conversion: interface {} is nil, not models.KvInput [recovered, repanicked]  

测试报错中：`Operations completed too slowly 126.013904ms/op > 33.333333ms/op`  
每次操作平均耗时 126ms。这个数字绝对不是巧合！在分布式的实验中：  
	`126ms` ≈ `100ms`（你的 Raft 心跳间隔） + `26ms`（网络与处理延迟）  
**根本原因不在你现在的 KVServer 代码里，而是在你底层的 `raft/raft.go` 的实现里！**  
raft.go 中 `Start(command interface{})` 函数，在 Leader 成功将 command 追加到本地日志并收到大多数回复后，没有立刻推进`commitIndex` 并应用日志，这就导致系统只能傻傻地等待你后台的某个心跳定时器（或 Apply 定时器）在几十甚至一百毫秒后醒来，才发现 `matchIndex` 已经过半，才会去修改 `commitIndex` 并写入 `applyCh`。这个“傻等”的间隙，就是 126ms 延迟的罪魁祸首  

```bash
$ make RUN="-run 4B" kvraft1
go build -race -o main/kvraft1d main/kvraft1d.go
cd kvraft1 && go test -v -race -run 4B
=== RUN   TestBasic4B
Test: one client (4B basic) (reliable network)...
  ... Passed --  time  4.1s #peers 5 #RPCs   320 #Ops   66
--- PASS: TestBasic4B (4.79s)
=== RUN   TestSpeed4B
Test: one client (4B speed) (reliable network)...
2026/05/06 17:47:06 dur 126.013904ms 33.333333ms
2026/05/06 17:47:06 19: 1
2026/05/06 17:47:06 20: 64
2026/05/06 17:47:06 21: 113
2026/05/06 17:47:06 22: 108
2026/05/06 17:47:06 23: 99
2026/05/06 17:47:06 24: 115
2026/05/06 17:47:06 25: 94
2026/05/06 17:47:06 26: 93
2026/05/06 17:47:06 27: 95
2026/05/06 17:47:06 28: 86
2026/05/06 17:47:06 29: 99
2026/05/06 17:47:06 30: 32
2026/05/06 17:47:06 31: 1
    kvraft_test.go:162: Operations completed too slowly 126.013904ms/op > 33.333333ms/op
info: wrote visualization to /tmp/porcupine-1266453052.html
--- FAIL: TestSpeed4B (126.89s)
=== RUN   TestConcurrent4B
Test: many clients (4B many clients) (reliable network)...
  ... Passed --  time  6.4s #peers 5 #RPCs  1189 #Ops  366
--- PASS: TestConcurrent4B (6.96s)
=== RUN   TestUnreliable4B
Test: many clients (4B many clients) (unreliable network)...
  ... Passed --  time  5.7s #peers 5 #RPCs  1202 #Ops  278
--- PASS: TestUnreliable4B (6.28s)
=== RUN   TestOnePartition4B
Test: one client (4B progress in majority) (unreliable network)...
  ... Passed --  time  1.0s #peers 5 #RPCs    86 #Ops    4
Test: no progress in minority (4B) (unreliable network)...
  ... Passed --  time  1.8s #peers 5 #RPCs   187 #Ops    7
Test: completion after heal (4B) (unreliable network)...
  ... Passed --  time  1.1s #peers 5 #RPCs    63 #Ops    4
--- PASS: TestOnePartition4B (4.49s)
=== RUN   TestManyPartitionsOneClient4B
Test: partitions, one client (4B partitions, one client) (reliable network)...
  ... Passed --  time  9.3s #peers 5 #RPCs   508 #Ops   58
--- PASS: TestManyPartitionsOneClient4B (9.91s)
=== RUN   TestManyPartitionsManyClients4B
Test: partitions, many clients (4B partitions, many clients (4B)) (reliable network)...
  ... Passed --  time 12.5s #peers 5 #RPCs  1885 #Ops  382
--- PASS: TestManyPartitionsManyClients4B (13.02s)
=== RUN   TestPersistOneClient4B
Test: restarts, one client (4B restarts, one client 4B ) (reliable network)...
  ... Passed --  time  8.5s #peers 5 #RPCs   408 #Ops   58
--- PASS: TestPersistOneClient4B (9.03s)
=== RUN   TestPersistConcurrent4B
Test: restarts, many clients (4B restarts, many clients) (reliable network)...
  ... Passed --  time 11.5s #peers 5 #RPCs  2000 #Ops  366
--- PASS: TestPersistConcurrent4B (12.10s)
=== RUN   TestPersistConcurrentUnreliable4B
Test: restarts, many clients (4B restarts, many clients ) (unreliable network)...
  ... Passed --  time 10.1s #peers 5 #RPCs  1215 #Ops  286
--- PASS: TestPersistConcurrentUnreliable4B (10.67s)
=== RUN   TestPersistPartition4B
Test: restarts, partitions, many clients (4B restarts, partitions, many clients) (reliable network)...
  ... Passed --  time 17.4s #peers 5 #RPCs  2402 #Ops  334
--- PASS: TestPersistPartition4B (18.00s)
=== RUN   TestPersistPartitionUnreliable4B
Test: restarts, partitions, many clients (4B restarts, partitions, many clients) (unreliable network)...
  ... Passed --  time 15.0s #peers 5 #RPCs  1331 #Ops  278
--- PASS: TestPersistPartitionUnreliable4B (15.58s)
=== RUN   TestPersistPartitionUnreliableLinearizable4B
Test: restarts, partitions, random keys, many clients (4B restarts, partitions, random keys, many clients) (unreliable network)...
  ... Passed --  time 16.9s #peers 7 #RPCs  5136 #Ops  540
--- PASS: TestPersistPartitionUnreliableLinearizable4B (17.69s)
FAIL
exit status 1
FAIL    6.5840/kvraft1  255.440s
make: *** [Makefile:23: kvraft1] Error 1
```

```go
$ make RUN="-run 4B" kvraft1
go build -race -o main/kvraft1d main/kvraft1d.go
cd kvraft1 && go test -v -race -run 4B
=== RUN   TestBasic4B
Test: one client (4B basic) (reliable network)...
  ... Passed --  time  3.9s #peers 5 #RPCs   320 #Ops   66
--- PASS: TestBasic4B (4.51s)
=== RUN   TestSpeed4B
Test: one client (4B speed) (reliable network)...
2026/05/06 17:51:39 dur 126.651309ms 33.333333ms
2026/05/06 17:51:39 20: 66
2026/05/06 17:51:39 21: 102
2026/05/06 17:51:39 22: 101
2026/05/06 17:51:39 23: 110
2026/05/06 17:51:39 24: 83
2026/05/06 17:51:39 25: 92
2026/05/06 17:51:39 26: 106
2026/05/06 17:51:39 27: 105
2026/05/06 17:51:39 28: 97
2026/05/06 17:51:39 29: 110
2026/05/06 17:51:39 30: 25
2026/05/06 17:51:39 31: 3
    kvraft_test.go:162: Operations completed too slowly 126.651309ms/op > 33.333333ms/op
info: wrote visualization to /tmp/porcupine-4145408544.html
--- FAIL: TestSpeed4B (127.41s)
=== RUN   TestConcurrent4B
Test: many clients (4B many clients) (reliable network)...
  ... Passed --  time  6.9s #peers 5 #RPCs  1530 #Ops  406
--- PASS: TestConcurrent4B (7.50s)
=== RUN   TestUnreliable4B
Test: many clients (4B many clients) (unreliable network)...
  ... Passed --  time  5.6s #peers 5 #RPCs  1173 #Ops  258
--- PASS: TestUnreliable4B (6.16s)
=== RUN   TestOnePartition4B
Test: one client (4B progress in majority) (unreliable network)...
  ... Passed --  time  2.3s #peers 5 #RPCs   192 #Ops    4
Test: no progress in minority (4B) (unreliable network)...
  ... Passed --  time  1.9s #peers 5 #RPCs   206 #Ops    8
Test: completion after heal (4B) (unreliable network)...
  ... Passed --  time  1.1s #peers 5 #RPCs    68 #Ops    5
--- PASS: TestOnePartition4B (5.98s)
=== RUN   TestManyPartitionsOneClient4B
Test: partitions, one client (4B partitions, one client) (reliable network)...
  ... Passed --  time 11.5s #peers 5 #RPCs   657 #Ops   66
--- PASS: TestManyPartitionsOneClient4B (12.01s)
=== RUN   TestManyPartitionsManyClients4B
Test: partitions, many clients (4B partitions, many clients (4B)) (reliable network)...
  ... Passed --  time  6.9s #peers 5 #RPCs  1430 #Ops  264
--- FAIL: TestManyPartitionsManyClients4B (7.51s)
panic: interface conversion: interface {} is nil, not models.KvInput [recovered, repanicked]

goroutine 25810 [running]:
testing.tRunner.func1.2({0x878820, 0xc0003770b0})
        /usr/local/go/src/testing/testing.go:1974 +0x419
testing.tRunner.func1()
        /usr/local/go/src/testing/testing.go:1977 +0x67f
panic({0x878820?, 0xc0003770b0?})
        /usr/local/go/src/runtime/panic.go:860 +0x13a
6.5840/models1.init.func4({0x0, 0x0}, {0x8a3060, 0xc00052b170})
        /home/zxc/6.5840/src/models1/kv.go:69 +0x4b3
github.com/anishathalye/porcupine.computeVisualizationData({0x8f1a80, 0x8f1a70, 0x8f1a88, 0x8f1a90, 0x8f1a78, 0x8f1a98, 0x8f1a60}, {{0xc00063a948, 0x1, 0x1}, ...})
        /home/zxc/go/pkg/mod/github.com/anishathalye/porcupine@v1.0.3/visualization.go:157 +0x988
github.com/anishathalye/porcupine.Visualize({0x8f1a80, 0x0, 0x8f1a88, 0x8f1a90, 0x0, 0x8f1a98, 0x0}, {{0xc00063a948, 0x1, 0x1}, ...}, ...)
        /home/zxc/go/pkg/mod/github.com/anishathalye/porcupine@v1.0.3/visualization.go:231 +0x125
6.5840/kvtest1.checkPorcupine(0xc0000d2488, 0xc00065f280, 0x3b9aca00)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:105 +0xfcc
6.5840/kvtest1.(*Test).CheckPorcupineT(...)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:185
6.5840/kvtest1.(*Test).CheckPorcupine(...)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:178
6.5840/kvraft1.(*Test).GenericTest(0xc0000be690)
        /home/zxc/6.5840/src/kvraft1/kvraft_test.go:70 +0x612
6.5840/kvraft1.TestManyPartitionsManyClients4B(0xc0000d2488)
        /home/zxc/6.5840/src/kvraft1/kvraft_test.go:296 +0x8f
testing.tRunner(0xc0000d2488, 0x8f0ee8)
        /usr/local/go/src/testing/testing.go:2036 +0x21d
created by testing.(*T).Run in goroutine 1
        /usr/local/go/src/testing/testing.go:2101 +0xb13
exit status 2
FAIL    6.5840/kvraft1  171.105s
make: *** [Makefile:23: kvraft1] Error 1
```

**修改方案**  
	在`Start` 函数中，找到 `AppendEntries` 收到 `reply.Success == true` 的那部分代码，加入“检查多数派并立刻更新 commitIndex”的逻辑  

```go
func (rf *Raft) Start(command interface{}) (int, int, bool) {
	index := -1
	term := -1
	isLeader := true

	// Your code here (3B).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	isLeader = (rf.state == 0)
	term = rf.currentTerm
	// 如果是 Leader, 将 command 加入 log, 在 serverTask 将 command 复制给其他 server
	if isLeader == true {
		entry := LogEntry{
			Command: command,
			Term:    rf.currentTerm,
		}
		rf.log = append(rf.log, entry)
		rf.persist()
		// 同步更新自己的 matchIndex
		rf.matchIndex[rf.me] = len(rf.log) + rf.X - 1
		index = len(rf.log) + rf.X - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d X %d", rf.currentTerm, rf.me, command, index, rf.X)
		// 创建协程并发处理 Replicate log，不等待返回, 否则新指令进来后，要等 leaderTask 下一次 100~150ms 的轮询
		for idx := range rf.peers {
			if idx == rf.me {
				continue
			}
			if rf.X >= rf.nextIndex[idx] {
				// InstallSnapshot
				args := new(InstallSnapshotArgs)
				args.Data = rf.snapShot
				args.LastIncludeIndex = rf.X
				args.LastIncludedTerm = rf.log[0].Term
				args.Term = rf.currentTerm
				go func(target int) {
					reply := new(InstallSnapshotReply)
					ok := rf.sendInstallSnapshot(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 RPC 响应处理里写死循环重试。下一次循环会自动根据更新后的 nextIndex 带上正确的快照或日志去重试
					if ok == true {
						// 防止处理由于网络延迟导致的过期 RPC 响应
						if rf.currentTerm != args.Term {
							return
						}
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.state = 2
							rf.votedFor = -1
							// rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else {
							// install snapshot 成功, 更新 nextIndex 和 matchIndex
							// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
							newMatchIndex := rf.X
							newNextIndex := newMatchIndex + 1

							if newMatchIndex > rf.matchIndex[target] {
								rf.matchIndex[target] = newMatchIndex
								rf.nextIndex[target] = newNextIndex
							}
							return
						}
					}
				}(idx)
			} else {
				// AppendEntries
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex-rf.X].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if rf.X+len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log)+rf.X; jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx-rf.X])
					}
				}
				go func(target int) {
					reply := new(AppendEntriesReply)
					ok := rf.sendAppendEntries(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
					if ok == true {
						// 防止处理由于网络延迟导致的过期 RPC 响应
						if rf.currentTerm != args.Term {
							return
						}
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.state = 2
							rf.votedFor = -1
							// rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else if reply.Success == false && rf.currentTerm == reply.Term { // 改成 == 同一个 Term
							if reply.ConflictingEntryTerm == -1 {
								rf.nextIndex[target] = reply.FirstIndex
							} else {
								flag := false
								for idx := len(rf.log) - 1; idx >= 0; idx-- {
									if rf.log[idx].Term == reply.ConflictingEntryTerm {
										rf.nextIndex[target] = rf.X + idx + 1
										flag = true
										break
									}
								}
								if flag == false {
									rf.nextIndex[target] = reply.FirstIndex
								}
							}
							// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
							if rf.nextIndex[target] < 1 {
								rf.nextIndex[target] = 1
							}
							// log.Printf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
							// DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
						} else if reply.Success == true {
							// replicate log 成功, 更新 nextIndex 和 matchIndex
							// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
							// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
							// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
							// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
							newMatchIndex := args.PrevLogIndex + len(args.Entries)
							newNextIndex := newMatchIndex + 1

							if newMatchIndex > rf.matchIndex[target] {
								rf.matchIndex[target] = newMatchIndex
								rf.nextIndex[target] = newNextIndex
							}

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
							// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
							return
						}
					}
				}(idx)
			}

		}
	}
	// DPrintf("Start Follower %d Command %d", rf.me, command)
	return index, term, isLeader
}
```

将 leaderTask 函数中每个协程结束时更新应用日志改为只有`AppendEntries` 收到 `reply.Success == true`时才更新应用日志，速度提升  

```go
func (rf *Raft) leaderTask() {
	for true {
		rf.mu.Lock()
		// 领导者
		// Leader Task
		if rf.state == 0 {
			// DPrintf("hearbeat server %d", rf.me)

			// 创建协程并发处理 Leader Task，不等待返回
			for idx := range rf.peers {
				if idx == rf.me {
					continue
				}
				if rf.X >= rf.nextIndex[idx] {
					// InstallSnapshot
					args := new(InstallSnapshotArgs)
					args.Data = rf.snapShot
					args.LastIncludeIndex = rf.X
					args.LastIncludedTerm = rf.log[0].Term
					args.Term = rf.currentTerm
					go func(target int) {
						reply := new(InstallSnapshotReply)
						ok := rf.sendInstallSnapshot(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						// 不要在 RPC 响应处理里写死循环重试。下一次循环会自动根据更新后的 nextIndex 带上正确的快照或日志去重试
						if ok == true {
							// 防止处理由于网络延迟导致的过期 RPC 响应
							if rf.currentTerm != args.Term {
								return
							}
							// 发现 Term 比自己更大的，转变为 Follower
							if rf.currentTerm < reply.Term {
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								rf.state = 2
								rf.votedFor = -1
								// rf.persist()
								rf.currentTerm = reply.Term
								rf.persist()
								return
							} else {
								// install snapshot 成功, 更新 nextIndex 和 matchIndex
								// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
								newMatchIndex := rf.X
								newNextIndex := newMatchIndex + 1

								if newMatchIndex > rf.matchIndex[target] {
									rf.matchIndex[target] = newMatchIndex
									rf.nextIndex[target] = newNextIndex
								}
								return
							}
						}
					}(idx)
				} else {
					// AppendEntries
					args := new(AppendEntriesArgs)
					args.Term = rf.currentTerm
					args.LeaderCommit = rf.commitIndex
					args.PrevLogIndex = rf.nextIndex[idx] - 1
					args.PreLogTerm = rf.log[args.PrevLogIndex-rf.X].Term
					// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
					if rf.X+len(rf.log)-1 >= rf.nextIndex[idx] {
						// Follower 的 log 和自己不符合，发送 Leader 的 log
						for jdx := rf.nextIndex[idx]; jdx < len(rf.log)+rf.X; jdx++ {
							args.Entries = append(args.Entries, rf.log[jdx-rf.X])
						}
					}
					go func(target int) {
						reply := new(AppendEntriesReply)
						ok := rf.sendAppendEntries(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
						if ok == true {
							// 防止处理由于网络延迟导致的过期 RPC 响应
							if rf.currentTerm != args.Term {
								return
							}
							// 发现 Term 比自己更大的，转变为 Follower
							if rf.currentTerm < reply.Term {
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								rf.state = 2
								rf.votedFor = -1
								// rf.persist()
								rf.currentTerm = reply.Term
								rf.persist()
								return
							} else if reply.Success == false && rf.currentTerm == reply.Term { // 改成 == 同一个 Term
								if reply.ConflictingEntryTerm == -1 {
									rf.nextIndex[target] = reply.FirstIndex
								} else {
									flag := false
									for idx := len(rf.log) - 1; idx >= 0; idx-- {
										if rf.log[idx].Term == reply.ConflictingEntryTerm {
											rf.nextIndex[target] = rf.X + idx + 1
											flag = true
											break
										}
									}
									if flag == false {
										rf.nextIndex[target] = reply.FirstIndex
									}
								}
								// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
								if rf.nextIndex[target] < 1 {
									rf.nextIndex[target] = 1
								}
								// log.Printf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
								// DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
							} else if reply.Success == true {
								// replicate log 成功, 更新 nextIndex 和 matchIndex
								// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
								// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
								// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
								// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
								newMatchIndex := args.PrevLogIndex + len(args.Entries)
								newNextIndex := newMatchIndex + 1

								if newMatchIndex > rf.matchIndex[target] {
									rf.matchIndex[target] = newMatchIndex
									rf.nextIndex[target] = newNextIndex
								}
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
								// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				}

			}
		}
		rf.mu.Unlock()
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次, 则 serverTask 100~150 ms 执行一次
		// 暂停 100~150 ms, 等待超时
		ms := 100 + (rand.Int63() % 50)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}
```

修改之后，目前错误只剩下 panic: interface conversion: interface {} is nil, not models.KvInput [recovered, repanicked]  
	panic 发生在 `models1/kv.go:69` 的 `DescribeOperation` 中对 `input` 做类型断言时：  

```go
inp := input.(KvInput)  // input 为 nil，panic
```

​	调用链是 `checkPorcupine` → `porcupine.Visualize` → `computeVisualizationData`。在 `computeVisualizationData` 中，遍历已排序的 entries 时，处理 return entry 时会通过 `callValue[elem.id]` 查找对应的 call entry 的 value。如果 return entry 在排序后出现在 call entry 之前，`callValue[elem.id]` 就是 nil，传给 `DescribeOperation` 就 panic 了  
​	`kvtest1/porcupine.go:48`：  

```go
var t0 = time.Unix(0, 0)
```

​	`time.Unix(0, 0)` 没有单调时钟读数（monotonic clock reading），所以 `time.Since(t0)` 实际使用的是墙上时钟（wall clock）。墙上时钟可能因 NTP 调整、VM 暂停等原因回退，导致某次操作的 `Return` 时间戳 < `Call` 时间戳，进而使 porcupine 排序把 return entry 排到了 call entry 前面  

```bash
$ make RUN="-run 4B" kvraft1
go build -race -o main/kvraft1d main/kvraft1d.go
cd kvraft1 && go test -v -race -run 4B
=== RUN   TestBasic4B
Test: one client (4B basic) (reliable network)...
  ... Passed --  time  3.1s #peers 5 #RPCs  1602 #Ops  562
--- PASS: TestBasic4B (3.66s)
=== RUN   TestSpeed4B
Test: one client (4B speed) (reliable network)...
2026/05/06 20:05:50 dur 21.167641ms 33.333333ms
2026/05/06 20:05:50 0: 35
2026/05/06 20:05:50 1: 153
2026/05/06 20:05:50 2: 149
2026/05/06 20:05:50 3: 147
2026/05/06 20:05:50 4: 117
2026/05/06 20:05:50 5: 164
2026/05/06 20:05:50 6: 136
2026/05/06 20:05:50 7: 73
2026/05/06 20:05:50 8: 18
2026/05/06 20:05:50 9: 5
2026/05/06 20:05:50 10: 1
2026/05/06 20:05:50 12: 1
2026/05/06 20:05:50 15: 1
  ... Passed --  time 21.4s #peers 3 #RPCs  3477 #Ops 1002
--- PASS: TestSpeed4B (21.69s)
=== RUN   TestConcurrent4B
Test: many clients (4B many clients) (reliable network)...
  ... Passed --  time  3.8s #peers 5 #RPCs  2775 #Ops  802
--- PASS: TestConcurrent4B (4.35s)
=== RUN   TestUnreliable4B
Test: many clients (4B many clients) (unreliable network)...
  ... Passed --  time  3.9s #peers 5 #RPCs  1908 #Ops  526
--- PASS: TestUnreliable4B (4.46s)
=== RUN   TestOnePartition4B
Test: one client (4B progress in majority) (unreliable network)...
  ... Passed --  time  1.0s #peers 5 #RPCs    93 #Ops    4
Test: no progress in minority (4B) (unreliable network)...
  ... Passed --  time  1.6s #peers 5 #RPCs   179 #Ops    7
Test: completion after heal (4B) (unreliable network)...
  ... Passed --  time  1.1s #peers 5 #RPCs    67 #Ops    4
--- PASS: TestOnePartition4B (4.22s)
=== RUN   TestManyPartitionsOneClient4B
Test: partitions, one client (4B partitions, one client) (reliable network)...
  ... Passed --  time 11.8s #peers 5 #RPCs  1932 #Ops  518
--- PASS: TestManyPartitionsOneClient4B (12.39s)
=== RUN   TestManyPartitionsManyClients4B
Test: partitions, many clients (4B partitions, many clients (4B)) (reliable network)...
  ... Passed --  time  1.2s #peers 5 #RPCs  1739 #Ops  334
--- FAIL: TestManyPartitionsManyClients4B (1.73s)
panic: interface conversion: interface {} is nil, not models.KvInput [recovered, repanicked]

goroutine 32438 [running]:
testing.tRunner.func1.2({0x878820, 0xc0005f65d0})
        /usr/local/go/src/testing/testing.go:1974 +0x419
testing.tRunner.func1()
        /usr/local/go/src/testing/testing.go:1977 +0x67f
panic({0x878820?, 0xc0005f65d0?})
        /usr/local/go/src/runtime/panic.go:860 +0x13a
6.5840/models1.init.func4({0x0, 0x0}, {0x8a3060, 0xc000232c60})
        /home/zxc/6.5840/src/models1/kv.go:69 +0x4b3
github.com/anishathalye/porcupine.computeVisualizationData({0x8f1a80, 0x8f1a70, 0x8f1a88, 0x8f1a90, 0x8f1a78, 0x8f1a98, 0x8f1a60}, {{0xc000622738, 0x1, 0x1}, ...})
        /home/zxc/go/pkg/mod/github.com/anishathalye/porcupine@v1.0.3/visualization.go:157 +0x988
github.com/anishathalye/porcupine.Visualize({0x8f1a80, 0x0, 0x8f1a88, 0x8f1a90, 0x0, 0x8f1a98, 0x0}, {{0xc000622738, 0x1, 0x1}, ...}, ...)
        /home/zxc/go/pkg/mod/github.com/anishathalye/porcupine@v1.0.3/visualization.go:231 +0x125
6.5840/kvtest1.checkPorcupine(0xc00001cd88, 0xc000608fa0, 0x3b9aca00)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:105 +0xfcc
6.5840/kvtest1.(*Test).CheckPorcupineT(...)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:185
6.5840/kvtest1.(*Test).CheckPorcupine(...)
        /home/zxc/6.5840/src/kvtest1/porcupine.go:178
6.5840/kvraft1.(*Test).GenericTest(0xc000136690)
        /home/zxc/6.5840/src/kvraft1/kvraft_test.go:70 +0x612
6.5840/kvraft1.TestManyPartitionsManyClients4B(0xc00001cd88)
        /home/zxc/6.5840/src/kvraft1/kvraft_test.go:296 +0x8f
testing.tRunner(0xc00001cd88, 0x8f0ee8)
        /usr/local/go/src/testing/testing.go:2036 +0x21d
created by testing.(*T).Run in goroutine 1
        /usr/local/go/src/testing/testing.go:2101 +0xb13
exit status 2
FAIL    6.5840/kvraft1  52.521s
make: *** [Makefile:23: kvraft1] Error 1
```

**修复方案**  
	将 `t0` 改为 `time.Now()`，这样 `time.Since(t0)` 就会使用单调时钟（因为 `time.Now()` 带有单调时钟读数），保证时间戳永远不会回退：

```go
var t0 = time.Now()
```

​	`time.Unix(0, 0)` 没有单调时钟读数，所以 `time.Since(t0)` 用的其实是墙上时钟，可能在 WSL2 环境下因时钟回退导致某次操作的 `Return < Call`。porcupine 在 `computeVisualizationData` 中按时间排序 entry，return entry 排到 call entry 前面就会导致 `callValue[id]` 为 nil，从而 panic  
​	这是 MIT 官方 6.5840 已知问题，很多学生都遇到过，一般助教会允许这个修改  
​	更改之后测试通过，连续运行 5 次没有报错  

```bash
$ make RUN="-run 4B" kvraft1
go build -race -o main/kvraft1d main/kvraft1d.go
cd kvraft1 && go test -v -race -run 4B
=== RUN   TestBasic4B
Test: one client (4B basic) (reliable network)...
  ... Passed --  time  3.1s #peers 5 #RPCs  1344 #Ops  490
--- PASS: TestBasic4B (3.68s)
=== RUN   TestSpeed4B
Test: one client (4B speed) (reliable network)...
2026/05/07 00:41:56 dur 22.001031ms 33.333333ms
2026/05/07 00:41:56 1: 155
2026/05/07 00:41:56 2: 131
2026/05/07 00:41:56 3: 146
2026/05/07 00:41:56 4: 184
2026/05/07 00:41:56 5: 132
2026/05/07 00:41:56 6: 161
2026/05/07 00:41:56 7: 71
2026/05/07 00:41:56 8: 12
2026/05/07 00:41:56 9: 6
2026/05/07 00:41:56 11: 2
  ... Passed --  time 22.3s #peers 3 #RPCs  3566 #Ops 1002
--- PASS: TestSpeed4B (22.65s)
=== RUN   TestConcurrent4B
Test: many clients (4B many clients) (reliable network)...
  ... Passed --  time  3.8s #peers 5 #RPCs  2401 #Ops  818
--- PASS: TestConcurrent4B (4.37s)
=== RUN   TestUnreliable4B
Test: many clients (4B many clients) (unreliable network)...
  ... Passed --  time  4.1s #peers 5 #RPCs  1969 #Ops  554
--- PASS: TestUnreliable4B (4.68s)
=== RUN   TestOnePartition4B
Test: one client (4B progress in majority) (unreliable network)...
  ... Passed --  time  0.8s #peers 5 #RPCs    77 #Ops    4
Test: no progress in minority (4B) (unreliable network)...
  ... Passed --  time  1.1s #peers 5 #RPCs   116 #Ops    7
Test: completion after heal (4B) (unreliable network)...
  ... Passed --  time  1.0s #peers 5 #RPCs    62 #Ops    4
--- PASS: TestOnePartition4B (3.47s)
=== RUN   TestManyPartitionsOneClient4B
Test: partitions, one client (4B partitions, one client) (reliable network)...
  ... Passed --  time 10.4s #peers 5 #RPCs  1801 #Ops  506
--- PASS: TestManyPartitionsOneClient4B (10.99s)
=== RUN   TestManyPartitionsManyClients4B
Test: partitions, many clients (4B partitions, many clients (4B)) (reliable network)...
  ... Passed --  time 10.4s #peers 5 #RPCs  2652 #Ops  838
--- PASS: TestManyPartitionsManyClients4B (10.94s)
=== RUN   TestPersistOneClient4B
Test: restarts, one client (4B restarts, one client 4B ) (reliable network)...
  ... Passed --  time  7.8s #peers 5 #RPCs  1432 #Ops  430
--- PASS: TestPersistOneClient4B (8.36s)
=== RUN   TestPersistConcurrent4B
Test: restarts, many clients (4B restarts, many clients) (reliable network)...
  ... Passed --  time  8.3s #peers 5 #RPCs  2478 #Ops  738
--- PASS: TestPersistConcurrent4B (8.88s)
=== RUN   TestPersistConcurrentUnreliable4B
Test: restarts, many clients (4B restarts, many clients ) (unreliable network)...
  ... Passed --  time  9.0s #peers 5 #RPCs  1893 #Ops  458
--- PASS: TestPersistConcurrentUnreliable4B (9.49s)
=== RUN   TestPersistPartition4B
Test: restarts, partitions, many clients (4B restarts, partitions, many clients) (reliable network)...
  ... Passed --  time 14.2s #peers 5 #RPCs  2798 #Ops  726
--- PASS: TestPersistPartition4B (14.76s)
=== RUN   TestPersistPartitionUnreliable4B
Test: restarts, partitions, many clients (4B restarts, partitions, many clients) (unreliable network)...
  ... Passed --  time 14.0s #peers 5 #RPCs  2199 #Ops  530
--- PASS: TestPersistPartitionUnreliable4B (14.60s)
=== RUN   TestPersistPartitionUnreliableLinearizable4B
Test: restarts, partitions, random keys, many clients (4B restarts, partitions, random keys, many clients) (unreliable network)...
  ... Passed --  time 19.1s #peers 7 #RPCs  6489 #Ops  508
--- PASS: TestPersistPartitionUnreliableLinearizable4B (19.88s)
PASS
ok      6.5840/kvraft1  137.774s
```

## Part C: Key/value service with snapshots

### 通过测试代码

```go
// rsm.go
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

	// 移除 for true 死循环，只等一次！
	// 500ms 对于局域网 RPC 来说已经非常长了
	select {
	case res := <-ch:
		if res.op.Me == op.Me && res.op.Id == op.Id {
			return rpc.OK, res.reply
		}
		// log.Printf("op change")
		return rpc.ErrWrongLeader, nil

	case <-time.After(500 * time.Millisecond):
		// 超时说明当前节点遭遇了网络分区（假死 Leader）或日志被后续 Leader 覆盖。
		// 果断清理通道并让 Client 重试，绝对不要死循环检查 isleader 导致测试卡死。
		rsm.mu.Lock()
		delete(rsm.notifyChans, idx)
		rsm.mu.Unlock()
		return rpc.ErrWrongLeader, nil
	}
}

func (rsm *RSM) Reader() {
	for true {
		msg := <-rsm.applyCh
		if msg.CommandValid == true {
			// log.Printf("server %d msg Op %d index %d", rsm.me, msg.Command, msg.CommandIndex)
			op := msg.Command.(Op)
			rsm.mu.Lock()
			result := rsm.sm.DoOp(op.Req) // 传入 Req 而不是 Op
			// log.Printf("server %d result %s", rsm.me, result)
			ch, ok := rsm.notifyChans[msg.CommandIndex]
			if ok {
				ch <- applyResult{op: op, reply: result}
				delete(rsm.notifyChans, msg.CommandIndex) // 发送完毕即清理
			}
			// Each server takes snapshots independently, covering just the committed entries in its log
			if rsm.maxraftstate != -1&& rsm.maxraftstate < rsm.rf.PersistBytes(){
				snapShot := rsm.sm.Snapshot()
				// log.Printf("server %d rsm.maxraftstate %d rsm.rf.PersistBytes() %d", rsm.me, rsm.maxraftstate, rsm.rf.PersistBytes())
				rsm.rf.Snapshot(msg.CommandIndex, snapShot)
				// log.Printf("server %d rsm.maxraftstate %d rsm.rf.PersistBytes() %d", rsm.me, rsm.maxraftstate, rsm.rf.PersistBytes())
			}
			rsm.mu.Unlock()
		}else if msg.SnapshotValid == true {
			// log.Printf("server %d restore snapShot", rsm.me)
			rsm.sm.Restore(msg.Snapshot)
		}

	}
}

```

```go
// server.go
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

```

```go
// raft.go
package raft

// The file ../raftapi/raftapi.go defines the interface that raft must
// expose to servers (or the tester), but see comments below for each
// of these functions for more details.
//
// In addition,  Make() creates a new raft peer that implements the
// raft interface.

import (
	//	"bytes"

	"bytes"
	"math/rand"
	"sync"
	"time"

	//	"6.5840/labgob"
	"6.5840/labgob"
	"6.5840/labrpc"
	"6.5840/raftapi"
	tester "6.5840/tester1"
)

type LogEntry struct {
	Command interface{}
	Term    int
}

// A Go object implementing a single Raft peer.
type Raft struct {
	mu        sync.Mutex          // Lock to protect shared access to this peer's state
	peers     []*labrpc.ClientEnd // RPC end points of all peers
	persister *tester.Persister   // Object to hold this peer's persisted state
	me        int                 // this peer's index into peers[]

	// Your data here (3A, 3B, 3C).
	// Look at the paper's Figure 2 for a description of what
	// state a Raft server must maintain.
	// latest term server has seen (initialized to 0 on first boot, increases monotonically)
	currentTerm int
	// candidateId that received vote in current term (or null if none)
	votedFor int
	// log entries; each entry contains command for state machine, and term when entry was received by leader (first index is 1)
	log []LogEntry
	// 日志起始索引, 由于 index 为 0 处为 dummy Entry(无 snapShot 是 Term 为 0 的 Entry, 有 snapShot 是 snapShot 最后一个 Entry), 所以实际上是日志起始索引-1
	X int
	// 快照
	snapShot []byte

	// index of highest log entry known to be committed (initialized to 0, increases monotonically)
	commitIndex int
	// index of highest log entry applied to state machine (initialized to 0, increases monotonically)
	lastApplied int

	// for each server, index of the next log entry to send to that server (initialized to leader last log index + 1)
	nextIndex []int
	// for each server, index of highest log entry known to be replicated on server (initialized to 0, increases monotonically)
	matchIndex []int

	// 记录最后一次听到 Leader 或授予投票的时间
	lastHeartbeat time.Time
	// 0 表示 Leader, 1 表示 Candidate, 2 表示 Follower
	state int

	// applyCh is a channel on which the tester or service expects Raft to send ApplyMsg messages
	applyCh chan raftapi.ApplyMsg
	// 在更新 commitIndex 的地方唤醒 serverTask
	applyCond *sync.Cond
}

// return currentTerm and whether this server
// believes it is the leader.
func (rf *Raft) GetState() (int, bool) {

	var term int
	var isleader bool
	// Your code here (3A).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	term = rf.currentTerm
	isleader = (rf.state == 0)

	return term, isleader
}

// save Raft's persistent state to stable storage,
// where it can later be retrieved after a crash and restart.
// see paper's Figure 2 for a description of what should be persistent.
// before you've implemented snapshots, you should pass nil as the
// second argument to persister.Save().
// after you've implemented snapshots, pass the current snapshot
// (or nil if there's not yet a snapshot).
func (rf *Raft) persist() {
	// Your code here (3C).
	// Example:
	// w := new(bytes.Buffer)
	// e := labgob.NewEncoder(w)
	// e.Encode(rf.xxx)
	// e.Encode(rf.yyy)
	// raftstate := w.Bytes()
	// rf.persister.Save(raftstate, nil)
	// DPrintf("server %d persist", rf.me)
	w := new(bytes.Buffer)
	e := labgob.NewEncoder(w)
	// rf.mu.Lock()
	e.Encode(rf.currentTerm)
	e.Encode(rf.votedFor)
	e.Encode(rf.log)
	e.Encode(rf.X)
	// rf.mu.Unlock()
	// DPrintf("server %d persist Encode", rf.me)
	raftstate := w.Bytes()
	rf.persister.Save(raftstate, rf.snapShot)
	// DPrintf("server %d persist finined", rf.me)
}

// restore previously persisted state.
func (rf *Raft) readPersist(data []byte) {
	if data == nil || len(data) < 1 { // bootstrap without any state?
		return
	}
	// Your code here (3C).
	// Example:
	// r := bytes.NewBuffer(data)
	// d := labgob.NewDecoder(r)
	// var xxx
	// var yyy
	// if d.Decode(&xxx) != nil ||
	//    d.Decode(&yyy) != nil {
	//   error...
	// } else {
	//   rf.xxx = xxx
	//   rf.yyy = yyy
	// }
	r := bytes.NewBuffer(data)
	d := labgob.NewDecoder(r)
	var currentTerm int
	var votedFor int
	var log []LogEntry
	var X int
	// d.Decode(&xxx) 会返回一个 error 对象
	if d.Decode(&currentTerm) != nil ||
		d.Decode(&votedFor) != nil ||
		d.Decode(&log) != nil ||
		d.Decode(&X) != nil {
		// 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
		DPrintf("server %d readPersist: decode error!", rf.me)
	} else {
		rf.mu.Lock()
		rf.currentTerm = currentTerm
		rf.votedFor = votedFor
		rf.log = log
		rf.X = X
		rf.mu.Unlock()
	}
}

// how many bytes in Raft's persisted log?
func (rf *Raft) PersistBytes() int {
	rf.mu.Lock()
	defer rf.mu.Unlock()
	return rf.persister.RaftStateSize()
}

// the service says it has created a snapshot that has
// all info up to and including index. this means the
// service no longer needs the log through (and including)
// that index. Raft should now trim its log as much as possible.
func (rf *Raft) Snapshot(index int, snapshot []byte) {
	// Your code here (3D).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	// 所有服务器各自更新
	// 如果只有 Leader 更新快照:
	// Follower 会撑爆内存：Follower 会一直留着所有旧日志，直到它也当选 Leader
	// 恢复极慢：如果 Follower 宕机重启，它必须从索引 1 开始重新重放（Replay）所有日志，这可能需要几小时，而有快照的话只需要几秒钟
	// snapshot 中包含部分当前 log
	if index > rf.X {
		rf.snapShot = snapshot
		// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
		tmp := make([]LogEntry, len(rf.log)-index+rf.X)
		copy(tmp, rf.log[index-rf.X:])
		// index 0 是 Dummy Entry
		rf.log = tmp
		rf.X = index
		rf.persist()
		if rf.commitIndex < rf.X {
			rf.commitIndex = rf.X
		}
		if rf.lastApplied < rf.X {
			rf.lastApplied = rf.X
		}
		DPrintf("Snapshot: server %d index %d", rf.me, index)
	}
}

// example RequestVote RPC arguments structure.
// field names must start with capital letters!
type RequestVoteArgs struct {
	// Your data here (3A, 3B).
	// candidate’s term
	Term int
	// candidate requesting vote
	CandidateId int
	// index of candidate’s last log entry
	LastLogIndex int
	// term of candidate’s last log entry
	LastLogTerm int
}

// example RequestVote RPC reply structure.
// field names must start with capital letters!
type RequestVoteReply struct {
	// Your data here (3A).
	// currentTerm, for candidate to update itself
	Term int
	// true means candidate received vote
	VoteGranted bool
}

// example RequestVote RPC handler.
func (rf *Raft) RequestVote(args *RequestVoteArgs, reply *RequestVoteReply) {
	// Your code here (3A, 3B).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	// DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	// 任期检查（门槛检查）
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
		return
	} else if args.Term > rf.currentTerm {
		// 遇到 Term 比自己大的，转变为 Follower
		rf.votedFor = -1
		// rf.persist()
		rf.currentTerm = args.Term
		// rf.persist()	// 最后统一persist
		rf.state = 2
	}
	// 投票资格检查（槽位检查）
	if rf.state == 2 && (rf.votedFor == -1 || rf.votedFor == args.CandidateId) {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1+rf.X <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			// rf.persist()	// 最后统一persist
			// DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
			rf.lastHeartbeat = time.Now()
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}
	rf.persist()
}

// example code to send a RequestVote RPC to a server.
// server is the index of the target server in rf.peers[].
// expects RPC arguments in args.
// fills in *reply with RPC reply, so caller should
// pass &reply.
// the types of the args and reply passed to Call() must be
// the same as the types of the arguments declared in the
// handler function (including whether they are pointers).
//
// The labrpc package simulates a lossy network, in which servers
// may be unreachable, and in which requests and replies may be lost.
// Call() sends a request and waits for a reply. If a reply arrives
// within a timeout interval, Call() returns true; otherwise
// Call() returns false. Thus Call() may not return for a while.
// A false return can be caused by a dead server, a live server that
// can't be reached, a lost request, or a lost reply.
//
// Call() is guaranteed to return (perhaps after a delay) *except* if the
// handler function on the server side does not return.  Thus there
// is no need to implement your own timeouts around Call().
//
// look at the comments in ../labrpc/labrpc.go for more details.
//
// if you're having trouble getting RPC to work, check that you've
// capitalized all field names in structs passed over RPC, and
// that the caller passes the address of the reply struct with &, not
// the struct itself.
func (rf *Raft) sendRequestVote(server int, args *RequestVoteArgs, reply *RequestVoteReply) bool {
	ok := rf.peers[server].Call("Raft.RequestVote", args, reply)
	return ok
}

type AppendEntriesArgs struct {
	// leader’s term
	Term int
	// index of log entry immediately preceding new ones
	PrevLogIndex int
	// term of prevLogIndex entry
	PreLogTerm int
	// log entries to store (empty for heartbeat; may send more than one for efficiency)
	Entries []LogEntry
	// leader’s commitIndex
	LeaderCommit int
}

type AppendEntriesReply struct {
	// currentTerm, for leader to update itself
	Term int
	// true if follower contained entry matching prevLogIndex and prevLogTerm
	Success bool
	// 优化
	// If desired, the protocol can be optimized to reduce the number of rejected AppendEntries RPCs. For example, when rejecting an AppendEntries request, the follower can include the term of the conflicting entry and the first index it stores for that term. With this information, the leader can decrement nextIndex to bypass all of the conflicting entries in that term; one AppendEntries RPC will be required for each term with conflicting entries, rather than one RPC per entry. In practice, we doubt this optimization is necessary, since failures happen infrequently and it is unlikely that there will be many inconsistent entries.
	// 冲突条目的术语及其为该术语存储的第一个索引
	ConflictingEntryTerm int
	FirstIndex           int
}

func (rf *Raft) AppendEntries(args *AppendEntriesArgs, reply *AppendEntriesReply) {
	rf.mu.Lock()
	defer rf.mu.Unlock()
	// DPrintf("LeaderId %d   server %d term %d   args.Term %d", args.LeaderId, rf.me, rf.currentTerm, args.Term)
	// 任期（Term）检查
	if args.Term < rf.currentTerm {
		// Reply false if term < currentTerm
		// 当前服务器 Term 更大, 返回 Term
		reply.Success = false
		reply.Term = rf.currentTerm
		return
	} else if args.Term >= rf.currentTerm {
		// 只有在 Term 合法时，才承认这是合法的 Leader 并重置定时器
		// 更新任期并确保自己转为 Follower
		rf.lastHeartbeat = time.Now()
		rf.state = 2
		// Raft 规定 votedFor 只有在任期增加（Term Increase）时才能重置为 -1
		if args.Term > rf.currentTerm {
			rf.votedFor = -1
			rf.currentTerm = args.Term
			rf.persist()
		}
	}
	// 日志一致性检查
	if args.PrevLogIndex >= len(rf.log)+rf.X || (args.PrevLogIndex < len(rf.log)+rf.X && args.PrevLogIndex-rf.X > 0 && rf.log[args.PrevLogIndex-rf.X].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log)+rf.X {
			// 回退一个 Term
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex-rf.X].Term
			idx := args.PrevLogIndex
			// 必须增加 idx > 0 的判断，防止越界到 0 甚至 -1
			for idx-rf.X > 0 && rf.log[idx-rf.X].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			// 回退到当前 server log 末尾
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log) + rf.X
		}
		// DPrintf("reply.ConflictingEntryTerm %d   reply.FirstIndex %d	len(rf.log) %d", reply.ConflictingEntryTerm, reply.FirstIndex, len(rf.log))
		return
	}
	// 解决冲突, 追加新日志
	// if args.Entries != nil {
	// 	DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
	// 	DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex-rf.X].Term, args.PreLogTerm)
	// }
	reply.Success = true
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	// 追加 log
	modified := false
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log)+rf.X && index+args.PrevLogIndex+1-rf.X > 0 && rf.log[index+args.PrevLogIndex+1-rf.X].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1-rf.X] // 发现冲突，截断
			modified = true
		}
		if index+args.PrevLogIndex+1 >= len(rf.log)+rf.X {
			rf.log = append(rf.log, entry)
			modified = true
		}
	}
	// 追加完日志后统一写入磁盘, 防止拖慢 Follower 的响应速度，导致 Leader 认为 Follower 掉线，从而引发不必要的选举和超时失败
	if modified {
		rf.persist()
	}
	// 更新提交索引
	// If leaderCommit > commitIndex, set commitIndex = min(leaderCommit, index of last new entry)
	if args.LeaderCommit > rf.commitIndex {
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)+rf.X-1)
		// 唤醒 serverTask, 应用 log
		rf.applyCond.Broadcast()
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
	return ok
}

type InstallSnapshotArgs struct {
	// leader’s term
	Term int
	// the snapshot replaces all entries up through and including this index
	LastIncludeIndex int
	// term of lastIncludedIndex
	LastIncludedTerm int
	// raw bytes of the snapshot
	Data []byte
}

type InstallSnapshotReply struct {
	// currentTerm, for leader to update itself
	Term int
}

func (rf *Raft) InstallSnapshot(args *InstallSnapshotArgs, reply *InstallSnapshotReply) {
	rf.mu.Lock()
	// 任期（Term）检查
	if args.Term < rf.currentTerm {
		// Reply immediately if term < currentTerm
		// 当前服务器 Term 更大, 返回 Term
		reply.Term = rf.currentTerm
		rf.mu.Unlock()
		return
	} else if args.Term >= rf.currentTerm {
		// 只有在 Term 合法时，才承认这是合法的 Leader 并重置定时器
		// 更新任期并确保自己转为 Follower
		rf.lastHeartbeat = time.Now()
		rf.state = 2
		// Raft 规定 votedFor 只有在任期增加（Term Increase）时才能重置为 -1
		if args.Term > rf.currentTerm {
			rf.votedFor = -1
			rf.currentTerm = args.Term
			// rf.persist()	// 最后统一persist
		}
		reply.Term = rf.currentTerm
	}
	// 过时的 snapshot
	if args.LastIncludeIndex <= rf.X {
		rf.persist()
		rf.mu.Unlock()
		return
	}
	// Write data into snapshot file
	// Save snapshot file, discard any existing or partial snapshot with a smaller index
	rf.snapShot = args.Data
	rf.lastApplied = max(rf.lastApplied, args.LastIncludeIndex)
	rf.commitIndex = max(rf.commitIndex, args.LastIncludeIndex)
	// rf.persist()	// 最后统一persist
	// DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
	// If existing log entry has same index and term as snapshot’s last included entry, retain log entries following it and reply
	for idx := 0; idx < len(rf.log); idx++ {
		if idx+rf.X == args.LastIncludeIndex && rf.log[idx].Term == args.LastIncludedTerm {
			rf.X = rf.X + idx
			// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
			tmp := make([]LogEntry, len(rf.log)-idx+1)
			// index 0 是 Dummy Entry
			copy(tmp, rf.log[idx:])
			rf.log = tmp
			rf.persist()
			// When a follower's Raft code receives an InstallSnapshot RPC, it can use the applyCh to send the snapshot to the service in an ApplyMsg. The ApplyMsg struct definition in raftapi/raftapi.go already contains the fields you will need (and which the tester expects). Take care that these snapshots only advance the service's state, and don't cause it to move backwards
			// 构造一个特殊的 ApplyMsg
			msg := raftapi.ApplyMsg{
				SnapshotValid: true,                  // 告诉测试框架：这是一个快照，不是普通日志
				Snapshot:      args.Data,             // 这里的 Data 是 Leader 发来的快照原始字节
				SnapshotIndex: args.LastIncludeIndex, // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
				SnapshotTerm:  args.LastIncludedTerm,
			}
			rf.mu.Unlock()
			rf.applyCh <- msg
			// DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
			return
		}
	}
	// Discard the entire log
	rf.X = args.LastIncludeIndex
	// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
	tmp := make([]LogEntry, 1)
	// index 0 是 Dummy Entry
	copy(tmp, rf.log[len(rf.log)-1:])
	rf.log = tmp
	rf.persist()
	// When a follower's Raft code receives an InstallSnapshot RPC, it can use the applyCh to send the snapshot to the service in an ApplyMsg. The ApplyMsg struct definition in raftapi/raftapi.go already contains the fields you will need (and which the tester expects). Take care that these snapshots only advance the service's state, and don't cause it to move backwards
	// 构造一个特殊的 ApplyMsg
	msg := raftapi.ApplyMsg{
		SnapshotValid: true,                  // 告诉测试框架：这是一个快照，不是普通日志
		Snapshot:      args.Data,             // 这里的 Data 是 Leader 发来的快照原始字节
		SnapshotIndex: args.LastIncludeIndex, // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
		SnapshotTerm:  args.LastIncludedTerm,
	}
	rf.mu.Unlock()
	rf.applyCh <- msg
	// DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
}

func (rf *Raft) sendInstallSnapshot(server int, args *InstallSnapshotArgs, reply *InstallSnapshotReply) bool {
	ok := rf.peers[server].Call("Raft.InstallSnapshot", args, reply)
	return ok
}

// the service using Raft (e.g. a k/v server) wants to start
// agreement on the next command to be appended to Raft's log. if this
// server isn't the leader, returns false. otherwise start the
// agreement and return immediately. there is no guarantee that this
// command will ever be committed to the Raft log, since the leader
// may fail or lose an election.
//
// the first return value is the index that the command will appear at
// if it's ever committed. the second return value is the current
// term. the third return value is true if this server believes it is
// the leader.
func (rf *Raft) Start(command interface{}) (int, int, bool) {
	index := -1
	term := -1
	isLeader := true

	// Your code here (3B).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	isLeader = (rf.state == 0)
	term = rf.currentTerm
	// 如果是 Leader, 将 command 加入 log, 在 serverTask 将 command 复制给其他 server
	if isLeader == true {
		entry := LogEntry{
			Command: command,
			Term:    rf.currentTerm,
		}
		rf.log = append(rf.log, entry)
		rf.persist()
		// 同步更新自己的 matchIndex
		rf.matchIndex[rf.me] = len(rf.log) + rf.X - 1
		index = len(rf.log) + rf.X - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d X %d", rf.currentTerm, rf.me, command, index, rf.X)
		// 创建协程并发处理 Replicate log，不等待返回, 否则新指令进来后，要等 leaderTask 下一次 100~150ms 的轮询
		for idx := range rf.peers {
			if idx == rf.me {
				continue
			}
			if rf.X >= rf.nextIndex[idx] {
				DPrintf("server %d install rf.X %d rf.nextIndex[idx] %d", idx, rf.X, rf.nextIndex[idx])
				// InstallSnapshot
				args := new(InstallSnapshotArgs)
				args.Data = rf.snapShot
				args.LastIncludeIndex = rf.X
				args.LastIncludedTerm = rf.log[0].Term
				args.Term = rf.currentTerm
				go func(target int) {
					reply := new(InstallSnapshotReply)
					ok := rf.sendInstallSnapshot(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 RPC 响应处理里写死循环重试。下一次循环会自动根据更新后的 nextIndex 带上正确的快照或日志去重试
					if ok == true {
						// 防止处理由于网络延迟导致的过期 RPC 响应
						if rf.currentTerm != args.Term {
							return
						}
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.state = 2
							rf.votedFor = -1
							// rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else {
							// install snapshot 成功, 更新 nextIndex 和 matchIndex
							// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
							newMatchIndex := rf.X
							newNextIndex := newMatchIndex + 1

							if newMatchIndex > rf.matchIndex[target] {
								rf.matchIndex[target] = newMatchIndex
								rf.nextIndex[target] = newNextIndex
							}
							DPrintf("install snapshot success")
							return
						}
					}
				}(idx)
			} else {
				DPrintf("server %d append", idx)
				// AppendEntries
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex-rf.X].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if rf.X+len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log)+rf.X; jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx-rf.X])
					}
				}
				go func(target int) {
					reply := new(AppendEntriesReply)
					ok := rf.sendAppendEntries(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
					if ok == true {
						// 防止处理由于网络延迟导致的过期 RPC 响应
						if rf.currentTerm != args.Term {
							return
						}
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.state = 2
							rf.votedFor = -1
							// rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else if reply.Success == false && rf.currentTerm == reply.Term { // 改成 == 同一个 Term
							if reply.ConflictingEntryTerm == -1 {
								rf.nextIndex[target] = reply.FirstIndex
							} else {
								flag := false
								for idx := len(rf.log) - 1; idx >= 0; idx-- {
									if rf.log[idx].Term == reply.ConflictingEntryTerm {
										rf.nextIndex[target] = rf.X + idx + 1
										flag = true
										break
									}
								}
								if flag == false {
									rf.nextIndex[target] = reply.FirstIndex
								}
							}
							// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
							// 不能强制兜底为 rf.X+1, 可能有服务器先接收到 AppendEntires 再接收到 InstallSnapShot, 强制兜底会导致无法发起 InstallSnapShot, 从而丢失中间 log
							if rf.nextIndex[target] < 1 {
								rf.nextIndex[target] = 1
							}
							// DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
						} else if reply.Success == true {
							// replicate log 成功, 更新 nextIndex 和 matchIndex
							// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
							// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
							// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
							// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
							newMatchIndex := args.PrevLogIndex + len(args.Entries)
							newNextIndex := newMatchIndex + 1

							if newMatchIndex > rf.matchIndex[target] {
								rf.matchIndex[target] = newMatchIndex
								rf.nextIndex[target] = newNextIndex
							}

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
							// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
							return
						}
					}
				}(idx)
			}

		}
	}
	// DPrintf("Start Follower %d Command %d", rf.me, command)
	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.

		// pause for a random amount of time between 50 and 350
		// milliseconds.
		// 暂停 300 到 600 ms, 等待超时
		ms := 300 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)

		rf.mu.Lock()
		// 醒来后，检查自己是不是 Leader
		if rf.state != 0 { // 只要不是 Leader 就需要检查超时
			// 检查过去这段时间内，是否收到过合法的心跳或投过票
			if time.Since(rf.lastHeartbeat) >= time.Duration(ms)*time.Millisecond {
				// 确实超时了，变身 Candidate 发起选举
				rf.currentTerm += 1
				rf.votedFor = rf.me // 投给自己
				rf.persist()
				rf.state = 1
				rf.lastHeartbeat = time.Now() // 重置自己的计时器
				// 触发 RequestVote RPC 的逻辑...
				// 统计获得票数
				count := 1
				// DPrintf("Term %d server %d election", rf.currentTerm, rf.me)
				args := new(RequestVoteArgs)
				args.Term = rf.currentTerm
				args.CandidateId = rf.me
				args.LastLogIndex = len(rf.log) + rf.X - 1
				args.LastLogTerm = rf.log[len(rf.log)-1].Term
				for idx := range rf.peers {
					if idx == rf.me {
						continue
					}
					// 创建协程并发处理投票，不等待返回
					go func(target int) {
						reply := new(RequestVoteReply)
						ok := rf.sendRequestVote(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						if ok == true {
							// 如果当前的 Term 已经变了，说明这个回复是旧选举的，直接丢弃！
							if rf.currentTerm != args.Term {
								return
							}
							if reply.VoteGranted == true {
								// 获得投票
								count++
								// DPrintf("%d", rf.votedFor)
								// 如果当前还是 Candidate, 且获得大多数投票，则成为领导者
								if rf.state == 1 && count > len(rf.peers)/2 {
									DPrintf("Term %d server %d Leader", rf.currentTerm, rf.me)
									rf.state = 0
									// 更新 nextIndex 和 matchIndex
									for idx := range rf.peers {
										rf.nextIndex[idx] = len(rf.log) + rf.X
										// 当前匹配的项为0, 不能从 rf.X 开始, 否则导致 InstallSnap 时更新错误
										rf.matchIndex[idx] = 0
									}
									// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
									rf.matchIndex[rf.me] = len(rf.log) + rf.X - 1
								}
							} else if rf.currentTerm < reply.Term {
								// 发现 Term 比自己更大的，转变为 Follower
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								// DPrintf("server %d become Follower", rf.me)
								rf.currentTerm = reply.Term
								// rf.persist()
								rf.votedFor = -1
								rf.persist()
								rf.state = 2
							}
						}
					}(idx)
				}
			}
		}
		rf.mu.Unlock()
	}
}

func (rf *Raft) leaderTask() {
	for true {
		rf.mu.Lock()
		// 领导者
		// Leader Task
		if rf.state == 0 {
			// DPrintf("hearbeat server %d", rf.me)

			// 创建协程并发处理 Leader Task，不等待返回
			for idx := range rf.peers {
				if idx == rf.me {
					continue
				}
				if rf.X >= rf.nextIndex[idx] {
					// InstallSnapshot
					args := new(InstallSnapshotArgs)
					args.Data = rf.snapShot
					args.LastIncludeIndex = rf.X
					args.LastIncludedTerm = rf.log[0].Term
					args.Term = rf.currentTerm
					go func(target int) {
						reply := new(InstallSnapshotReply)
						ok := rf.sendInstallSnapshot(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						// 不要在 RPC 响应处理里写死循环重试。下一次循环会自动根据更新后的 nextIndex 带上正确的快照或日志去重试
						if ok == true {
							// 防止处理由于网络延迟导致的过期 RPC 响应
							if rf.currentTerm != args.Term {
								return
							}
							// 发现 Term 比自己更大的，转变为 Follower
							if rf.currentTerm < reply.Term {
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								rf.state = 2
								rf.votedFor = -1
								// rf.persist()
								rf.currentTerm = reply.Term
								rf.persist()
								return
							} else {
								// install snapshot 成功, 更新 nextIndex 和 matchIndex
								// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
								newMatchIndex := rf.X
								newNextIndex := newMatchIndex + 1

								if newMatchIndex > rf.matchIndex[target] {
									rf.matchIndex[target] = newMatchIndex
									rf.nextIndex[target] = newNextIndex
								}
								DPrintf("server %d install snapshot success rf.X %d rf.nextIndex[target] %d", target, rf.X, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				} else {
					// AppendEntries
					args := new(AppendEntriesArgs)
					args.Term = rf.currentTerm
					args.LeaderCommit = rf.commitIndex
					args.PrevLogIndex = rf.nextIndex[idx] - 1
					args.PreLogTerm = rf.log[args.PrevLogIndex-rf.X].Term
					// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
					if rf.X+len(rf.log)-1 >= rf.nextIndex[idx] {
						// Follower 的 log 和自己不符合，发送 Leader 的 log
						for jdx := rf.nextIndex[idx]; jdx < len(rf.log)+rf.X; jdx++ {
							args.Entries = append(args.Entries, rf.log[jdx-rf.X])
						}
					}
					go func(target int) {
						reply := new(AppendEntriesReply)
						ok := rf.sendAppendEntries(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
						if ok == true {
							// 防止处理由于网络延迟导致的过期 RPC 响应
							if rf.currentTerm != args.Term {
								return
							}
							// 发现 Term 比自己更大的，转变为 Follower
							if rf.currentTerm < reply.Term {
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								rf.state = 2
								rf.votedFor = -1
								// rf.persist()
								rf.currentTerm = reply.Term
								rf.persist()
								return
							} else if reply.Success == false && rf.currentTerm == reply.Term { // 改成 == 同一个 Term
								if reply.ConflictingEntryTerm == -1 {
									rf.nextIndex[target] = reply.FirstIndex
								} else {
									flag := false
									for idx := len(rf.log) - 1; idx >= 0; idx-- {
										if rf.log[idx].Term == reply.ConflictingEntryTerm {
											rf.nextIndex[target] = rf.X + idx + 1
											flag = true
											break
										}
									}
									if flag == false {
										rf.nextIndex[target] = reply.FirstIndex
									}
								}
								// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
								// 不能强制兜底为 rf.X+1, 可能有服务器先接收到 AppendEntires 再接收到 InstallSnapShot, 强制兜底会导致无法发起 InstallSnapShot, 从而丢失中间 log
								if rf.nextIndex[target] < 1 {
									rf.nextIndex[target] = 1
								}
								// DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
							} else if reply.Success == true {
								// replicate log 成功, 更新 nextIndex 和 matchIndex
								// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
								// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
								// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
								// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
								newMatchIndex := args.PrevLogIndex + len(args.Entries)
								newNextIndex := newMatchIndex + 1

								if newMatchIndex > rf.matchIndex[target] {
									rf.matchIndex[target] = newMatchIndex
									rf.nextIndex[target] = newNextIndex
								}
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
								// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				}

			}
		}
		rf.mu.Unlock()
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次, 则 serverTask 100~150 ms 执行一次
		// 暂停 100~150 ms, 等待超时
		ms := 100 + (rand.Int63() % 50)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) serverTask() {
	for true {
		rf.mu.Lock()
		// 如果没有新日志需要 apply，就一直休眠，不消耗 CPU
		for rf.commitIndex <= rf.lastApplied {
			rf.applyCond.Wait() // 会自动释放锁并阻塞
		}
		// All Servers:
		// If commitIndex > lastApplied: increment lastApplied, apply log[lastApplied] to state machine
		// 所有服务器发现已经提交但是未应用 log 应用
		msgs := []raftapi.ApplyMsg{}
		for rf.commitIndex > rf.lastApplied {
			rf.lastApplied++
			var msg raftapi.ApplyMsg
			msg.CommandValid = true
			// 只放 Command
			msg.Command = rf.log[rf.lastApplied-rf.X].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied-rf.X].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			rf.applyCh <- msg
		}
		// 暂停 10 ms, 等待超时
		// ms := 10
		// time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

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

	// DPrintf("server %d readPersist", rf.me)
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())
	// DPrintf("server %d readPersist finihed", rf.me)

	// 读取 snapShot 并应用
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

```bash
$ make RUN="-run 4C" kvraft1
go build -race -o main/kvraft1d main/kvraft1d.go
cd kvraft1 && go test -v -race -run 4C
=== RUN   TestSnapshotRPC4C
Test: snapshots, one client (4C SnapshotsRPC) (reliable network)...
Test: InstallSnapshot RPC (4C) (reliable network)...
  ... Passed --  time  2.1s #peers 3 #RPCs   310 #Ops   72
--- PASS: TestSnapshotRPC4C (2.50s)
=== RUN   TestSnapshotSize4C
Test: snapshots, one client (4C snapshot size is reasonable) (reliable network)...
  ... Passed --  time  4.6s #peers 3 #RPCs  2810 #Ops 1200
--- PASS: TestSnapshotSize4C (4.97s)
=== RUN   TestSpeed4C
Test: snapshots, one client (4C speed) (reliable network)...
2026/05/08 00:55:55 dur 5.332535ms 33.333333ms
2026/05/08 00:55:55 0: 450
2026/05/08 00:55:55 1: 544
2026/05/08 00:55:55 2: 5
2026/05/08 00:55:55 3: 1
  ... Passed --  time  5.4s #peers 3 #RPCs  3166 #Ops 1002
--- PASS: TestSpeed4C (5.89s)
=== RUN   TestSnapshotRecover4C
Test: restarts, snapshots, one client (4C restarts, snapshots, one client) (reliable network)...
  ... Passed --  time  7.8s #peers 5 #RPCs  2095 #Ops  742
--- PASS: TestSnapshotRecover4C (8.40s)
=== RUN   TestSnapshotRecoverManyClients4C
Test: restarts, snapshots, many clients (4C restarts, snapshots, many clients ) (reliable network)...
info: linearizability check timed out, assuming history is ok
info: linearizability check timed out, assuming history is ok
info: linearizability check timed out, assuming history is ok
  ... Passed --  time 13.3s #peers 5 #RPCs  7831 #Ops 2686
--- PASS: TestSnapshotRecoverManyClients4C (13.90s)
=== RUN   TestSnapshotUnreliable4C
Test: snapshots, many clients (4C unreliable net, snapshots, many clients) (unreliable network)...
  ... Passed --  time  3.7s #peers 5 #RPCs  2237 #Ops  626
--- PASS: TestSnapshotUnreliable4C (4.25s)
=== RUN   TestSnapshotUnreliableRecover4C
Test: restarts, snapshots, many clients (4C unreliable net, restarts, snapshots, many clients) (unreliable network)...
  ... Passed --  time  8.4s #peers 5 #RPCs  2074 #Ops  526
--- PASS: TestSnapshotUnreliableRecover4C (8.91s)
=== RUN   TestSnapshotUnreliableRecoverConcurrentPartition4C
Test: restarts, partitions, snapshots, many clients (4C unreliable net, restarts, partitions, snapshots, many clients) (unreliable network)...
  ... Passed --  time 14.9s #peers 5 #RPCs  2515 #Ops  610
--- PASS: TestSnapshotUnreliableRecoverConcurrentPartition4C (15.51s)
=== RUN   TestSnapshotUnreliableRecoverConcurrentPartitionLinearizable4C
Test: restarts, partitions, snapshots, random keys, many clients (4C unreliable net, restarts, partitions, snapshots, random keys, many clients) (unreliable network)...
  ... Passed --  time 16.8s #peers 7 #RPCs  6220 #Ops  992
--- PASS: TestSnapshotUnreliableRecoverConcurrentPartitionLinearizable4C (17.57s)
PASS
ok      6.5840/kvraft1  82.913s
```

## 整体测试

### 通过测试代码

```go
// raft.go
package raft

// The file ../raftapi/raftapi.go defines the interface that raft must
// expose to servers (or the tester), but see comments below for each
// of these functions for more details.
//
// In addition,  Make() creates a new raft peer that implements the
// raft interface.

import (
	//	"bytes"

	"bytes"
	"math/rand"
	"sync"
	"time"

	//	"6.5840/labgob"
	"6.5840/labgob"
	"6.5840/labrpc"
	"6.5840/raftapi"
	tester "6.5840/tester1"
)

type LogEntry struct {
	Command interface{}
	Term    int
}

// A Go object implementing a single Raft peer.
type Raft struct {
	mu        sync.Mutex          // Lock to protect shared access to this peer's state
	peers     []*labrpc.ClientEnd // RPC end points of all peers
	persister *tester.Persister   // Object to hold this peer's persisted state
	me        int                 // this peer's index into peers[]

	// Your data here (3A, 3B, 3C).
	// Look at the paper's Figure 2 for a description of what
	// state a Raft server must maintain.
	// latest term server has seen (initialized to 0 on first boot, increases monotonically)
	currentTerm int
	// candidateId that received vote in current term (or null if none)
	votedFor int
	// log entries; each entry contains command for state machine, and term when entry was received by leader (first index is 1)
	log []LogEntry
	// 日志起始索引, 由于 index 为 0 处为 dummy Entry(无 snapShot 是 Term 为 0 的 Entry, 有 snapShot 是 snapShot 最后一个 Entry), 所以实际上是日志起始索引-1
	X int
	// 快照
	snapShot []byte

	// index of highest log entry known to be committed (initialized to 0, increases monotonically)
	commitIndex int
	// index of highest log entry applied to state machine (initialized to 0, increases monotonically)
	lastApplied int

	// for each server, index of the next log entry to send to that server (initialized to leader last log index + 1)
	nextIndex []int
	// for each server, index of highest log entry known to be replicated on server (initialized to 0, increases monotonically)
	matchIndex []int

	// 记录最后一次听到 Leader 或授予投票的时间
	lastHeartbeat time.Time
	// 0 表示 Leader, 1 表示 Candidate, 2 表示 Follower
	state int

	// applyCh is a channel on which the tester or service expects Raft to send ApplyMsg messages
	applyCh chan raftapi.ApplyMsg
	// 在更新 commitIndex 的地方唤醒 serverTask
	applyCond *sync.Cond
}

// return currentTerm and whether this server
// believes it is the leader.
func (rf *Raft) GetState() (int, bool) {

	var term int
	var isleader bool
	// Your code here (3A).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	term = rf.currentTerm
	isleader = (rf.state == 0)

	return term, isleader
}

// save Raft's persistent state to stable storage,
// where it can later be retrieved after a crash and restart.
// see paper's Figure 2 for a description of what should be persistent.
// before you've implemented snapshots, you should pass nil as the
// second argument to persister.Save().
// after you've implemented snapshots, pass the current snapshot
// (or nil if there's not yet a snapshot).
func (rf *Raft) persist() {
	// Your code here (3C).
	// Example:
	// w := new(bytes.Buffer)
	// e := labgob.NewEncoder(w)
	// e.Encode(rf.xxx)
	// e.Encode(rf.yyy)
	// raftstate := w.Bytes()
	// rf.persister.Save(raftstate, nil)
	// DPrintf("server %d persist", rf.me)
	w := new(bytes.Buffer)
	e := labgob.NewEncoder(w)
	// rf.mu.Lock()
	e.Encode(rf.currentTerm)
	e.Encode(rf.votedFor)
	e.Encode(rf.log)
	e.Encode(rf.X)
	// rf.mu.Unlock()
	// DPrintf("server %d persist Encode", rf.me)
	raftstate := w.Bytes()
	rf.persister.Save(raftstate, rf.snapShot)
	// DPrintf("server %d persist finined", rf.me)
}

// restore previously persisted state.
func (rf *Raft) readPersist(data []byte) {
	if data == nil || len(data) < 1 { // bootstrap without any state?
		return
	}
	// Your code here (3C).
	// Example:
	// r := bytes.NewBuffer(data)
	// d := labgob.NewDecoder(r)
	// var xxx
	// var yyy
	// if d.Decode(&xxx) != nil ||
	//    d.Decode(&yyy) != nil {
	//   error...
	// } else {
	//   rf.xxx = xxx
	//   rf.yyy = yyy
	// }
	r := bytes.NewBuffer(data)
	d := labgob.NewDecoder(r)
	var currentTerm int
	var votedFor int
	var log []LogEntry
	var X int
	// d.Decode(&xxx) 会返回一个 error 对象
	if d.Decode(&currentTerm) != nil ||
		d.Decode(&votedFor) != nil ||
		d.Decode(&log) != nil ||
		d.Decode(&X) != nil {
		// 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
		DPrintf("server %d readPersist: decode error!", rf.me)
	} else {
		rf.mu.Lock()
		rf.currentTerm = currentTerm
		rf.votedFor = votedFor
		rf.log = log
		rf.X = X
		rf.mu.Unlock()
	}
}

// how many bytes in Raft's persisted log?
func (rf *Raft) PersistBytes() int {
	rf.mu.Lock()
	defer rf.mu.Unlock()
	return rf.persister.RaftStateSize()
}

// the service says it has created a snapshot that has
// all info up to and including index. this means the
// service no longer needs the log through (and including)
// that index. Raft should now trim its log as much as possible.
func (rf *Raft) Snapshot(index int, snapshot []byte) {
	// Your code here (3D).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	// 所有服务器各自更新
	// 如果只有 Leader 更新快照:
	// Follower 会撑爆内存：Follower 会一直留着所有旧日志，直到它也当选 Leader
	// 恢复极慢：如果 Follower 宕机重启，它必须从索引 1 开始重新重放（Replay）所有日志，这可能需要几小时，而有快照的话只需要几秒钟
	// snapshot 中包含部分当前 log
	if index > rf.X {
		rf.snapShot = snapshot
		// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
		tmp := make([]LogEntry, len(rf.log)-index+rf.X)
		copy(tmp, rf.log[index-rf.X:])
		// index 0 是 Dummy Entry
		rf.log = tmp
		rf.X = index
		rf.persist()
		if rf.commitIndex < rf.X {
			rf.commitIndex = rf.X
		}
		if rf.lastApplied < rf.X {
			rf.lastApplied = rf.X
		}
		DPrintf("Snapshot: server %d index %d", rf.me, index)
	}
}

// example RequestVote RPC arguments structure.
// field names must start with capital letters!
type RequestVoteArgs struct {
	// Your data here (3A, 3B).
	// candidate’s term
	Term int
	// candidate requesting vote
	CandidateId int
	// index of candidate’s last log entry
	LastLogIndex int
	// term of candidate’s last log entry
	LastLogTerm int
}

// example RequestVote RPC reply structure.
// field names must start with capital letters!
type RequestVoteReply struct {
	// Your data here (3A).
	// currentTerm, for candidate to update itself
	Term int
	// true means candidate received vote
	VoteGranted bool
}

// example RequestVote RPC handler.
func (rf *Raft) RequestVote(args *RequestVoteArgs, reply *RequestVoteReply) {
	// Your code here (3A, 3B).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	// DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	// 任期检查（门槛检查）
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
		return
	} else if args.Term > rf.currentTerm {
		// 遇到 Term 比自己大的，转变为 Follower
		rf.votedFor = -1
		// rf.persist()
		rf.currentTerm = args.Term
		// rf.persist()	// 最后统一persist
		rf.state = 2
	}
	// 投票资格检查（槽位检查）
	if rf.state == 2 && (rf.votedFor == -1 || rf.votedFor == args.CandidateId) {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1+rf.X <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			// rf.persist()	// 最后统一persist
			// DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
			rf.lastHeartbeat = time.Now()
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}
	rf.persist()
}

// example code to send a RequestVote RPC to a server.
// server is the index of the target server in rf.peers[].
// expects RPC arguments in args.
// fills in *reply with RPC reply, so caller should
// pass &reply.
// the types of the args and reply passed to Call() must be
// the same as the types of the arguments declared in the
// handler function (including whether they are pointers).
//
// The labrpc package simulates a lossy network, in which servers
// may be unreachable, and in which requests and replies may be lost.
// Call() sends a request and waits for a reply. If a reply arrives
// within a timeout interval, Call() returns true; otherwise
// Call() returns false. Thus Call() may not return for a while.
// A false return can be caused by a dead server, a live server that
// can't be reached, a lost request, or a lost reply.
//
// Call() is guaranteed to return (perhaps after a delay) *except* if the
// handler function on the server side does not return.  Thus there
// is no need to implement your own timeouts around Call().
//
// look at the comments in ../labrpc/labrpc.go for more details.
//
// if you're having trouble getting RPC to work, check that you've
// capitalized all field names in structs passed over RPC, and
// that the caller passes the address of the reply struct with &, not
// the struct itself.
func (rf *Raft) sendRequestVote(server int, args *RequestVoteArgs, reply *RequestVoteReply) bool {
	ok := rf.peers[server].Call("Raft.RequestVote", args, reply)
	return ok
}

type AppendEntriesArgs struct {
	// leader’s term
	Term int
	// index of log entry immediately preceding new ones
	PrevLogIndex int
	// term of prevLogIndex entry
	PreLogTerm int
	// log entries to store (empty for heartbeat; may send more than one for efficiency)
	Entries []LogEntry
	// leader’s commitIndex
	LeaderCommit int
}

type AppendEntriesReply struct {
	// currentTerm, for leader to update itself
	Term int
	// true if follower contained entry matching prevLogIndex and prevLogTerm
	Success bool
	// 优化
	// If desired, the protocol can be optimized to reduce the number of rejected AppendEntries RPCs. For example, when rejecting an AppendEntries request, the follower can include the term of the conflicting entry and the first index it stores for that term. With this information, the leader can decrement nextIndex to bypass all of the conflicting entries in that term; one AppendEntries RPC will be required for each term with conflicting entries, rather than one RPC per entry. In practice, we doubt this optimization is necessary, since failures happen infrequently and it is unlikely that there will be many inconsistent entries.
	// 冲突条目的术语及其为该术语存储的第一个索引
	ConflictingEntryTerm int
	FirstIndex           int
}

func (rf *Raft) AppendEntries(args *AppendEntriesArgs, reply *AppendEntriesReply) {
	rf.mu.Lock()
	defer rf.mu.Unlock()
	// DPrintf("LeaderId %d   server %d term %d   args.Term %d", args.LeaderId, rf.me, rf.currentTerm, args.Term)
	// 任期（Term）检查
	if args.Term < rf.currentTerm {
		// Reply false if term < currentTerm
		// 当前服务器 Term 更大, 返回 Term
		reply.Success = false
		reply.Term = rf.currentTerm
		return
	} else if args.Term >= rf.currentTerm {
		// 只有在 Term 合法时，才承认这是合法的 Leader 并重置定时器
		// 更新任期并确保自己转为 Follower
		rf.lastHeartbeat = time.Now()
		rf.state = 2
		// Raft 规定 votedFor 只有在任期增加（Term Increase）时才能重置为 -1
		if args.Term > rf.currentTerm {
			rf.votedFor = -1
			rf.currentTerm = args.Term
			rf.persist()
		}
	}
	// 日志一致性检查
	if args.PrevLogIndex >= len(rf.log)+rf.X || (args.PrevLogIndex < len(rf.log)+rf.X && args.PrevLogIndex-rf.X > 0 && rf.log[args.PrevLogIndex-rf.X].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log)+rf.X {
			// 回退一个 Term
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex-rf.X].Term
			idx := args.PrevLogIndex
			// 必须增加 idx > 0 的判断，防止越界到 0 甚至 -1
			for idx-rf.X > 0 && rf.log[idx-rf.X].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			// 回退到当前 server log 末尾
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log) + rf.X
		}
		// DPrintf("reply.ConflictingEntryTerm %d   reply.FirstIndex %d	len(rf.log) %d", reply.ConflictingEntryTerm, reply.FirstIndex, len(rf.log))
		return
	}
	// 解决冲突, 追加新日志
	// if args.Entries != nil {
	// 	DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
	// 	DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex-rf.X].Term, args.PreLogTerm)
	// }
	reply.Success = true
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	// 追加 log
	modified := false
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log)+rf.X && index+args.PrevLogIndex+1-rf.X > 0 && rf.log[index+args.PrevLogIndex+1-rf.X].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1-rf.X] // 发现冲突，截断
			modified = true
		}
		if index+args.PrevLogIndex+1 >= len(rf.log)+rf.X {
			rf.log = append(rf.log, entry)
			modified = true
		}
	}
	// 追加完日志后统一写入磁盘, 防止拖慢 Follower 的响应速度，导致 Leader 认为 Follower 掉线，从而引发不必要的选举和超时失败
	if modified {
		rf.persist()
	}
	// 更新提交索引
	// If leaderCommit > commitIndex, set commitIndex = min(leaderCommit, index of last new entry)
	if args.LeaderCommit > rf.commitIndex {
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)+rf.X-1)
		// 唤醒 serverTask, 应用 log
		rf.applyCond.Broadcast()
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
	return ok
}

type InstallSnapshotArgs struct {
	// leader’s term
	Term int
	// the snapshot replaces all entries up through and including this index
	LastIncludeIndex int
	// term of lastIncludedIndex
	LastIncludedTerm int
	// raw bytes of the snapshot
	Data []byte
}

type InstallSnapshotReply struct {
	// currentTerm, for leader to update itself
	Term int
}

func (rf *Raft) InstallSnapshot(args *InstallSnapshotArgs, reply *InstallSnapshotReply) {
	rf.mu.Lock()
	// 任期（Term）检查
	if args.Term < rf.currentTerm {
		// Reply immediately if term < currentTerm
		// 当前服务器 Term 更大, 返回 Term
		reply.Term = rf.currentTerm
		rf.mu.Unlock()
		return
	} else if args.Term >= rf.currentTerm {
		// 只有在 Term 合法时，才承认这是合法的 Leader 并重置定时器
		// 更新任期并确保自己转为 Follower
		rf.lastHeartbeat = time.Now()
		rf.state = 2
		// Raft 规定 votedFor 只有在任期增加（Term Increase）时才能重置为 -1
		if args.Term > rf.currentTerm {
			rf.votedFor = -1
			rf.currentTerm = args.Term
			// rf.persist()	// 最后统一persist
		}
		reply.Term = rf.currentTerm
	}
	// 过时的 snapshot
	if args.LastIncludeIndex <= rf.X {
		rf.persist()
		rf.mu.Unlock()
		return
	}
	// Write data into snapshot file
	// Save snapshot file, discard any existing or partial snapshot with a smaller index
	rf.snapShot = args.Data
	rf.lastApplied = max(rf.lastApplied, args.LastIncludeIndex)
	rf.commitIndex = max(rf.commitIndex, args.LastIncludeIndex)
	// rf.persist()	// 最后统一persist
	// DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
	// If existing log entry has same index and term as snapshot’s last included entry, retain log entries following it and reply
	for idx := 0; idx < len(rf.log); idx++ {
		if idx+rf.X == args.LastIncludeIndex && rf.log[idx].Term == args.LastIncludedTerm {
			rf.X = rf.X + idx
			// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
			tmp := make([]LogEntry, len(rf.log)-idx+1)
			// index 0 是 Dummy Entry
			copy(tmp, rf.log[idx:])
			rf.log = tmp
			rf.persist()
			// When a follower's Raft code receives an InstallSnapshot RPC, it can use the applyCh to send the snapshot to the service in an ApplyMsg. The ApplyMsg struct definition in raftapi/raftapi.go already contains the fields you will need (and which the tester expects). Take care that these snapshots only advance the service's state, and don't cause it to move backwards
			// 构造一个特殊的 ApplyMsg
			msg := raftapi.ApplyMsg{
				SnapshotValid: true,                  // 告诉测试框架：这是一个快照，不是普通日志
				Snapshot:      args.Data,             // 这里的 Data 是 Leader 发来的快照原始字节
				SnapshotIndex: args.LastIncludeIndex, // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
				SnapshotTerm:  args.LastIncludedTerm,
			}
			rf.applyCond.Broadcast()
			rf.mu.Unlock()
			rf.applyCh <- msg
			// DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
			return
		}
	}
	// Discard the entire log
	rf.X = args.LastIncludeIndex
	// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
	tmp := make([]LogEntry, 1)
	// index 0 是 Dummy Entry
	copy(tmp, rf.log[len(rf.log)-1:])
	rf.log = tmp
	rf.persist()
	// When a follower's Raft code receives an InstallSnapshot RPC, it can use the applyCh to send the snapshot to the service in an ApplyMsg. The ApplyMsg struct definition in raftapi/raftapi.go already contains the fields you will need (and which the tester expects). Take care that these snapshots only advance the service's state, and don't cause it to move backwards
	// 构造一个特殊的 ApplyMsg
	msg := raftapi.ApplyMsg{
		SnapshotValid: true,                  // 告诉测试框架：这是一个快照，不是普通日志
		Snapshot:      args.Data,             // 这里的 Data 是 Leader 发来的快照原始字节
		SnapshotIndex: args.LastIncludeIndex, // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
		SnapshotTerm:  args.LastIncludedTerm,
	}
	rf.applyCond.Broadcast()
	rf.mu.Unlock()
	rf.applyCh <- msg
	// DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
}

func (rf *Raft) sendInstallSnapshot(server int, args *InstallSnapshotArgs, reply *InstallSnapshotReply) bool {
	ok := rf.peers[server].Call("Raft.InstallSnapshot", args, reply)
	return ok
}

// the service using Raft (e.g. a k/v server) wants to start
// agreement on the next command to be appended to Raft's log. if this
// server isn't the leader, returns false. otherwise start the
// agreement and return immediately. there is no guarantee that this
// command will ever be committed to the Raft log, since the leader
// may fail or lose an election.
//
// the first return value is the index that the command will appear at
// if it's ever committed. the second return value is the current
// term. the third return value is true if this server believes it is
// the leader.
func (rf *Raft) Start(command interface{}) (int, int, bool) {
	index := -1
	term := -1
	isLeader := true

	// Your code here (3B).
	rf.mu.Lock()
	defer rf.mu.Unlock()
	isLeader = (rf.state == 0)
	term = rf.currentTerm
	// 如果是 Leader, 将 command 加入 log, 在 serverTask 将 command 复制给其他 server
	if isLeader == true {
		entry := LogEntry{
			Command: command,
			Term:    rf.currentTerm,
		}
		rf.log = append(rf.log, entry)
		rf.persist()
		// 同步更新自己的 matchIndex
		rf.matchIndex[rf.me] = len(rf.log) + rf.X - 1
		index = len(rf.log) + rf.X - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d X %d", rf.currentTerm, rf.me, command, index, rf.X)
		// 创建协程并发处理 Replicate log，不等待返回, 否则新指令进来后，要等 leaderTask 下一次 100~150ms 的轮询
		for idx := range rf.peers {
			if idx == rf.me {
				continue
			}
			if rf.X >= rf.nextIndex[idx] {
				DPrintf("server %d install rf.X %d rf.nextIndex[idx] %d", idx, rf.X, rf.nextIndex[idx])
				// InstallSnapshot
				args := new(InstallSnapshotArgs)
				args.Data = rf.snapShot
				args.LastIncludeIndex = rf.X
				args.LastIncludedTerm = rf.log[0].Term
				args.Term = rf.currentTerm
				go func(target int) {
					reply := new(InstallSnapshotReply)
					ok := rf.sendInstallSnapshot(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 RPC 响应处理里写死循环重试。下一次循环会自动根据更新后的 nextIndex 带上正确的快照或日志去重试
					if ok == true {
						// 防止处理由于网络延迟导致的过期 RPC 响应
						if rf.currentTerm != args.Term {
							return
						}
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.state = 2
							rf.votedFor = -1
							// rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else {
							// install snapshot 成功, 更新 nextIndex 和 matchIndex
							// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
							newMatchIndex := rf.X
							newNextIndex := newMatchIndex + 1

							if newMatchIndex > rf.matchIndex[target] {
								rf.matchIndex[target] = newMatchIndex
								rf.nextIndex[target] = newNextIndex
							}
							DPrintf("install snapshot success")
							return
						}
					}
				}(idx)
			} else {
				DPrintf("server %d append", idx)
				// AppendEntries
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex-rf.X].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if rf.X+len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log)+rf.X; jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx-rf.X])
					}
				}
				go func(target int) {
					reply := new(AppendEntriesReply)
					ok := rf.sendAppendEntries(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
					if ok == true {
						// 防止处理由于网络延迟导致的过期 RPC 响应
						if rf.currentTerm != args.Term {
							return
						}
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.state = 2
							rf.votedFor = -1
							// rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else if reply.Success == false && rf.currentTerm == reply.Term { // 改成 == 同一个 Term
							if reply.ConflictingEntryTerm == -1 {
								rf.nextIndex[target] = reply.FirstIndex
							} else {
								flag := false
								for idx := len(rf.log) - 1; idx >= 0; idx-- {
									if rf.log[idx].Term == reply.ConflictingEntryTerm {
										rf.nextIndex[target] = rf.X + idx + 1
										flag = true
										break
									}
								}
								if flag == false {
									rf.nextIndex[target] = reply.FirstIndex
								}
							}
							// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
							// 不能强制兜底为 rf.X+1, 可能有服务器先接收到 AppendEntires 再接收到 InstallSnapShot, 强制兜底会导致无法发起 InstallSnapShot, 从而丢失中间 log
							if rf.nextIndex[target] < 1 {
								rf.nextIndex[target] = 1
							}
							// DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
						} else if reply.Success == true {
							// replicate log 成功, 更新 nextIndex 和 matchIndex
							// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
							// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
							// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
							// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
							newMatchIndex := args.PrevLogIndex + len(args.Entries)
							newNextIndex := newMatchIndex + 1

							if newMatchIndex > rf.matchIndex[target] {
								rf.matchIndex[target] = newMatchIndex
								rf.nextIndex[target] = newNextIndex
							}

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
							// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
							return
						}
					}
				}(idx)
			}

		}
	}
	// DPrintf("Start Follower %d Command %d", rf.me, command)
	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.

		// pause for a random amount of time between 50 and 350
		// milliseconds.
		// 暂停 300 到 600 ms, 等待超时
		ms := 300 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)

		rf.mu.Lock()
		// 醒来后，检查自己是不是 Leader
		if rf.state != 0 { // 只要不是 Leader 就需要检查超时
			// 检查过去这段时间内，是否收到过合法的心跳或投过票
			if time.Since(rf.lastHeartbeat) >= time.Duration(ms)*time.Millisecond {
				// 确实超时了，变身 Candidate 发起选举
				rf.currentTerm += 1
				rf.votedFor = rf.me // 投给自己
				rf.persist()
				rf.state = 1
				rf.lastHeartbeat = time.Now() // 重置自己的计时器
				// 触发 RequestVote RPC 的逻辑...
				// 统计获得票数
				count := 1
				// DPrintf("Term %d server %d election", rf.currentTerm, rf.me)
				args := new(RequestVoteArgs)
				args.Term = rf.currentTerm
				args.CandidateId = rf.me
				args.LastLogIndex = len(rf.log) + rf.X - 1
				args.LastLogTerm = rf.log[len(rf.log)-1].Term
				for idx := range rf.peers {
					if idx == rf.me {
						continue
					}
					// 创建协程并发处理投票，不等待返回
					go func(target int) {
						reply := new(RequestVoteReply)
						ok := rf.sendRequestVote(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						if ok == true {
							// 如果当前的 Term 已经变了，说明这个回复是旧选举的，直接丢弃！
							if rf.currentTerm != args.Term {
								return
							}
							if reply.VoteGranted == true {
								// 获得投票
								count++
								// DPrintf("%d", rf.votedFor)
								// 如果当前还是 Candidate, 且获得大多数投票，则成为领导者
								if rf.state == 1 && count > len(rf.peers)/2 {
									DPrintf("Term %d server %d Leader", rf.currentTerm, rf.me)
									rf.state = 0
									// 更新 nextIndex 和 matchIndex
									for idx := range rf.peers {
										rf.nextIndex[idx] = len(rf.log) + rf.X
										// 当前匹配的项为0, 不能从 rf.X 开始, 否则导致 InstallSnap 时更新错误
										rf.matchIndex[idx] = 0
									}
									// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
									rf.matchIndex[rf.me] = len(rf.log) + rf.X - 1
								}
							} else if rf.currentTerm < reply.Term {
								// 发现 Term 比自己更大的，转变为 Follower
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								// DPrintf("server %d become Follower", rf.me)
								rf.currentTerm = reply.Term
								// rf.persist()
								rf.votedFor = -1
								rf.persist()
								rf.state = 2
							}
						}
					}(idx)
				}
			}
		}
		rf.mu.Unlock()
	}
}

func (rf *Raft) leaderTask() {
	for true {
		rf.mu.Lock()
		// 领导者
		// Leader Task
		if rf.state == 0 {
			// DPrintf("hearbeat server %d", rf.me)

			// 创建协程并发处理 Leader Task，不等待返回
			for idx := range rf.peers {
				if idx == rf.me {
					continue
				}
				if rf.X >= rf.nextIndex[idx] {
					// InstallSnapshot
					args := new(InstallSnapshotArgs)
					args.Data = rf.snapShot
					args.LastIncludeIndex = rf.X
					args.LastIncludedTerm = rf.log[0].Term
					args.Term = rf.currentTerm
					go func(target int) {
						reply := new(InstallSnapshotReply)
						ok := rf.sendInstallSnapshot(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						// 不要在 RPC 响应处理里写死循环重试。下一次循环会自动根据更新后的 nextIndex 带上正确的快照或日志去重试
						if ok == true {
							// 防止处理由于网络延迟导致的过期 RPC 响应
							if rf.currentTerm != args.Term {
								return
							}
							// 发现 Term 比自己更大的，转变为 Follower
							if rf.currentTerm < reply.Term {
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								rf.state = 2
								rf.votedFor = -1
								// rf.persist()
								rf.currentTerm = reply.Term
								rf.persist()
								return
							} else {
								// install snapshot 成功, 更新 nextIndex 和 matchIndex
								// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
								newMatchIndex := rf.X
								newNextIndex := newMatchIndex + 1

								if newMatchIndex > rf.matchIndex[target] {
									rf.matchIndex[target] = newMatchIndex
									rf.nextIndex[target] = newNextIndex
								}
								DPrintf("server %d install snapshot success rf.X %d rf.nextIndex[target] %d", target, rf.X, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				} else {
					// AppendEntries
					args := new(AppendEntriesArgs)
					args.Term = rf.currentTerm
					args.LeaderCommit = rf.commitIndex
					args.PrevLogIndex = rf.nextIndex[idx] - 1
					args.PreLogTerm = rf.log[args.PrevLogIndex-rf.X].Term
					// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
					if rf.X+len(rf.log)-1 >= rf.nextIndex[idx] {
						// Follower 的 log 和自己不符合，发送 Leader 的 log
						for jdx := rf.nextIndex[idx]; jdx < len(rf.log)+rf.X; jdx++ {
							args.Entries = append(args.Entries, rf.log[jdx-rf.X])
						}
					}
					go func(target int) {
						reply := new(AppendEntriesReply)
						ok := rf.sendAppendEntries(target, args, reply)
						rf.mu.Lock()
						defer rf.mu.Unlock()
						// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
						if ok == true {
							// 防止处理由于网络延迟导致的过期 RPC 响应
							if rf.currentTerm != args.Term {
								return
							}
							// 发现 Term 比自己更大的，转变为 Follower
							if rf.currentTerm < reply.Term {
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								rf.state = 2
								rf.votedFor = -1
								// rf.persist()
								rf.currentTerm = reply.Term
								rf.persist()
								return
							} else if reply.Success == false && rf.currentTerm == reply.Term { // 改成 == 同一个 Term
								if reply.ConflictingEntryTerm == -1 {
									rf.nextIndex[target] = reply.FirstIndex
								} else {
									flag := false
									for idx := len(rf.log) - 1; idx >= 0; idx-- {
										if rf.log[idx].Term == reply.ConflictingEntryTerm {
											rf.nextIndex[target] = rf.X + idx + 1
											flag = true
											break
										}
									}
									if flag == false {
										rf.nextIndex[target] = reply.FirstIndex
									}
								}
								// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
								// 不能强制兜底为 rf.X+1, 可能有服务器先接收到 AppendEntires 再接收到 InstallSnapShot, 强制兜底会导致无法发起 InstallSnapShot, 从而丢失中间 log
								if rf.nextIndex[target] < 1 {
									rf.nextIndex[target] = 1
								}
								// DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
							} else if reply.Success == true {
								// replicate log 成功, 更新 nextIndex 和 matchIndex
								// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
								// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
								// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
								// 单调递增，防止旧的延迟 RPC 响应让 nextIndex 和 matchIndex 倒退
								newMatchIndex := args.PrevLogIndex + len(args.Entries)
								newNextIndex := newMatchIndex + 1

								if newMatchIndex > rf.matchIndex[target] {
									rf.matchIndex[target] = newMatchIndex
									rf.nextIndex[target] = newNextIndex
								}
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
								// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				}

			}
		}
		rf.mu.Unlock()
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次, 则 serverTask 100~150 ms 执行一次
		// 暂停 100~150 ms, 等待超时
		ms := 100 + (rand.Int63() % 50)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) serverTask() {
	for true {
		rf.mu.Lock()
		// 如果没有新日志需要 apply，就一直休眠，不消耗 CPU
		for rf.commitIndex <= rf.lastApplied {
			rf.applyCond.Wait() // 会自动释放锁并阻塞
		}
		// All Servers:
		// If commitIndex > lastApplied: increment lastApplied, apply log[lastApplied] to state machine
		// 所有服务器发现已经提交但是未应用 log 应用
		msgs := []raftapi.ApplyMsg{}
		for rf.commitIndex > rf.lastApplied {
			rf.lastApplied++
			var msg raftapi.ApplyMsg
			msg.CommandValid = true
			// 只放 Command
			msg.Command = rf.log[rf.lastApplied-rf.X].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied-rf.X].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			rf.applyCh <- msg
		}
		// 暂停 10 ms, 等待超时
		// ms := 10
		// time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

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

	// DPrintf("server %d readPersist", rf.me)
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())
	// DPrintf("server %d readPersist finihed", rf.me)

	// 读取 snapShot 并应用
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

```go
// rsm.go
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
			if !isLeader{
				rsm.mu.Lock()
				delete(rsm.notifyChans, idx)
				rsm.mu.Unlock()
				return rpc.ErrWrongLeader, nil
			}
		}
	}
}

func (rsm *RSM) Reader() {
	var lastSnapshotIndex int  // 跟踪最近的快照索引
	for true {
		msg := <-rsm.applyCh
		if msg.CommandValid == true {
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
				if rsm.maxraftstate != -1&& rsm.maxraftstate < rsm.rf.PersistBytes(){
					snapShot := rsm.sm.Snapshot()
					// log.Printf("server %d rsm.maxraftstate %d rsm.rf.PersistBytes() %d", rsm.me, rsm.maxraftstate, rsm.rf.PersistBytes())
					rsm.rf.Snapshot(msg.CommandIndex, snapShot)
					// log.Printf("server %d rsm.maxraftstate %d rsm.rf.PersistBytes() %d", rsm.me, rsm.maxraftstate, rsm.rf.PersistBytes())
				}
			}
			rsm.mu.Unlock()
		}else if msg.SnapshotValid == true {
			// log.Printf("server %d restore snapShot", rsm.me)
			rsm.sm.Restore(msg.Snapshot)
			lastSnapshotIndex = msg.SnapshotIndex // ← 更新快照索引
		}

	}
}

```

```go
// client.go
package kvraft

import (
	"6.5840/kvsrv1/rpc"
	kvtest "6.5840/kvtest1"
	tester "6.5840/tester1"
)

type Clerk struct {
	clnt    *tester.Clnt
	servers []string
	leader  int // last successful leader (index into servers[])
	// You can add to this struct.
}

func MakeClerk(clnt *tester.Clnt, servers []string) kvtest.IKVClerk {
	ck := &Clerk{clnt: clnt, servers: servers}
	// You'll have to add code here.
	return ck
}

func (ck *Clerk) Leader() int {
	return ck.leader
}

// Get fetches the current value and version for a key.  It returns
// ErrNoKey if the key does not exist. It keeps trying forever in the
// face of all other errors.
//
// You can send an RPC to server i with code like this:
// ok := ck.clnt.Call(ck.servers[i], "KVServer.Get", &args, &reply)
//
// The types of args and reply (including whether they are pointers)
// must match the declared types of the RPC handler function's
// arguments. Additionally, reply must be passed as a pointer.
func (ck *Clerk) Get(key string) (string, rpc.Tversion, rpc.Err) {

	// You will have to modify this function.
	var args rpc.GetArgs
	args.Key = key
	for {
		var reply rpc.GetReply
		// log.Printf("client get server %d key %s", ck.leader, key)
		ok := ck.clnt.Call(ck.servers[ck.leader], "KVServer.Get", &args, &reply)
		if !ok || reply.Err == rpc.ErrWrongLeader {
			// send to a different kvserver
			ck.leader += 1
			if ck.leader >= len(ck.servers) {
				ck.leader -= len(ck.servers)
			}
			continue
		}
		if reply.Err == rpc.ErrNoKey {
			break
		} else if reply.Err == rpc.OK {
			return reply.Value, reply.Version, reply.Err
		}
	}
	// return "", 0, ""
	return "", 0, rpc.ErrNoKey
}

// Put updates key with value only if the version in the
// request matches the version of the key at the server.  If the
// versions numbers don't match, the server should return
// ErrVersion.  If Put receives an ErrVersion on its first RPC, Put
// should return ErrVersion, since the Put was definitely not
// performed at the server. If the server returns ErrVersion on a
// resend RPC, then Put must return ErrMaybe to the application, since
// its earlier RPC might have been processed by the server successfully
// but the response was lost, and the the Clerk doesn't know if
// the Put was performed or not.
//
// You can send an RPC to server i with code like this:
// ok := ck.clnt.Call(ck.servers[i], "KVServer.Put", &args, &reply)
//
// The types of args and reply (including whether they are pointers)
// must match the declared types of the RPC handler function's
// arguments. Additionally, reply must be passed as a pointer.
func (ck *Clerk) Put(key string, value string, version rpc.Tversion) rpc.Err {
	// You will have to modify this function.
	args := rpc.PutArgs{
		Key:     key,
		Value:   value,
		Version: version,
	}
	first := true
	for {
		var reply rpc.PutReply
		// log.Printf("client put server %d key %s value %s version %d", ck.leader, key, value, version)
		ok := ck.clnt.Call(ck.servers[ck.leader], "KVServer.Put", &args, &reply)
		if !ok || reply.Err == rpc.ErrWrongLeader {
			first = false
			// send to a different kvserver
			ck.leader += 1
			if ck.leader >= len(ck.servers) {
				ck.leader -= len(ck.servers)
			}
			continue
		}

		if reply.Err == rpc.OK {
			return rpc.OK
		}
		if reply.Err == rpc.ErrVersion {
			if first {
				return rpc.ErrVersion
			} else {
				return rpc.ErrMaybe
			}
		}
		return reply.Err
	}
	// return ""
}

```

```go
// server.go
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

```

```go
// porcupine.go
package kvtest

import (
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/anishathalye/porcupine"

	"6.5840/kvsrv1/rpc"
	models "6.5840/models1"
	tester "6.5840/tester1"
)

const linearizabilityCheckTimeout = 1 * time.Second

type OpLog struct {
	operations []porcupine.Operation
	sync.Mutex
}

func (log *OpLog) Len() int {
	log.Lock()
	defer log.Unlock()
	return len(log.operations)
}

func (log *OpLog) Append(op porcupine.Operation) {
	log.Lock()
	defer log.Unlock()
	log.operations = append(log.operations, op)
}

func (log *OpLog) Read() []porcupine.Operation {
	log.Lock()
	defer log.Unlock()
	ops := make([]porcupine.Operation, len(log.operations))
	copy(ops, log.operations)
	return ops
}

// to make sure timestamps use the monotonic clock, instead of computing
// absolute timestamps with `time.Now().UnixNano()` (which uses the wall
// clock), we measure time relative to `t0` using `time.Since(t0)`, which uses
// the monotonic clock
// var t0 = time.Unix(0, 0)
var t0 = time.Now()

func Get(cfg *tester.Config, ck IKVClerk, key string, log *OpLog, cli int) (string, rpc.Tversion, rpc.Err) {
	start := int64(time.Since(t0))
	val, ver, err := ck.Get(key)
	end := int64(time.Since(t0))
	cfg.OpInc()
	if log != nil {
		log.Append(porcupine.Operation{
			Input:    models.KvInput{Op: 0, Key: key},
			Output:   models.KvOutput{Value: val, Version: uint64(ver), Err: string(err)},
			Call:     start,
			Return:   end,
			ClientId: cli,
		})
	}
	return val, ver, err
}

func Put(cfg *tester.Config, ck IKVClerk, key string, value string, version rpc.Tversion, log *OpLog, cli int) rpc.Err {
	start := int64(time.Since(t0))
	err := ck.Put(key, value, version)
	end := int64(time.Since(t0))
	cfg.OpInc()
	if log != nil {
		log.Append(porcupine.Operation{
			Input:    models.KvInput{Op: 1, Key: key, Value: value, Version: uint64(version)},
			Output:   models.KvOutput{Err: string(err)},
			Call:     start,
			Return:   end,
			ClientId: cli,
		})
	}
	return err
}

// Checks that the log of Clerk.Put's and Clerk.Get's is linearizable (see
// linearizability-faq.txt)
func checkPorcupine(t *testing.T, opLog *OpLog, nsec time.Duration) {
	enabled := os.Getenv("VIS_ENABLE")
	fpath := os.Getenv("VIS_FILE")
	res, info := porcupine.CheckOperationsVerbose(models.KvModel, opLog.Read(), nsec)
	if res == porcupine.Illegal {
		var file *os.File
		var err error
		if fpath == "" {
			// Save the vis file in a temporary file.
			file, err = os.CreateTemp("", "porcupine-*.html")
		} else {
			file, err = os.OpenFile(fpath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0644)
		}
		if err != nil {
			fmt.Printf("info: failed to open visualization file %s (%v)\n", fpath, err)
		} else if enabled != "never" {
			// Don't produce visualization file if VIS_ENABLE is set to "never".
			annotations := tester.FinalizeAnnotations("test failed")
			info.AddAnnotations(annotations)
			err = porcupine.Visualize(models.KvModel, info, file)
			if err != nil {
				fmt.Printf("info: failed to write history visualization to %s\n", file.Name())
			} else {
				fmt.Printf("info: wrote history visualization to %s\n", file.Name())
			}
		}
		t.Fatal("history is not linearizable")
	} else if res == porcupine.Unknown {
		fmt.Println("info: linearizability check timed out, assuming history is ok")
	}

	// The result is either legal or unknown.
	if enabled == "always" && tester.GetAnnotationFinalized() {
		var file *os.File
		var err error
		if fpath == "" {
			// Save the vis file in a temporary file.
			file, err = os.CreateTemp("", "porcupine-*.html")
		} else {
			file, err = os.OpenFile(fpath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0644)
		}
		if err != nil {
			fmt.Printf("info: failed to open visualization file %s (%v)\n", fpath, err)
			return
		}
		annotations := tester.FinalizeAnnotations("test passed")
		info.AddAnnotations(annotations)
		err = porcupine.Visualize(models.KvModel, info, file)
		if err != nil {
			fmt.Printf("info: failed to write history visualization to %s\n", file.Name())
		} else {
			fmt.Printf("info: wrote history visualization to %s\n", file.Name())
		}
	}
}

// Porcupine
func (ts *Test) Get(ck IKVClerk, key string, cli int) (string, rpc.Tversion, rpc.Err) {
	start := int64(time.Since(t0))
	val, ver, err := ck.Get(key)
	end := int64(time.Since(t0))
	ts.OpInc()
	if ts.oplog != nil {
		ts.oplog.Append(porcupine.Operation{
			Input:    models.KvInput{Op: 0, Key: key},
			Output:   models.KvOutput{Value: val, Version: uint64(ver), Err: string(err)},
			Call:     start,
			Return:   end,
			ClientId: cli,
		})
	}
	return val, ver, err
}

// Porcupine
func (ts *Test) Put(ck IKVClerk, key string, value string, version rpc.Tversion, cli int) rpc.Err {
	start := int64(time.Since(t0))
	err := ck.Put(key, value, version)
	end := int64(time.Since(t0))
	if ts.oplog != nil {
		ts.oplog.Append(porcupine.Operation{
			Input:    models.KvInput{Op: 1, Key: key, Value: value, Version: uint64(version)},
			Output:   models.KvOutput{Err: string(err)},
			Call:     start,
			Return:   end,
			ClientId: cli,
		})
	}
	return err
}

func (ts *Test) CheckPorcupine() {
	ts.CheckPorcupineT(linearizabilityCheckTimeout)
}

func (ts *Test) CheckPorcupineT(nsec time.Duration) {
	// tester.RetrieveAnnotations() also clears the accumulated annotations so
	// that the vis file containing client operations (generated here) won't be
	// overridden by that without client operations (generated at cleanup time).
	checkPorcupine(ts.t, ts.oplog, nsec)
}

```

```bash
$ time { make RUN="-run 4A" rsm1 && make RUN="-run 4B" kvraft1 && make RUN="-run 4C" kvraft1; }
go build -race -o main/rsm1d main/rsm1d.go
cd kvraft1/rsm; go test -v -race -run 4A
=== RUN   TestBasic4A
Test RSM basic (reliable network)...
  ... Passed --  time  1.4s #peers 3 #RPCs    42 #Ops   10
--- PASS: TestBasic4A (1.70s)
=== RUN   TestConcurrent4A
Test concurrent submit (reliable network)...
  ... Passed --  time  0.6s #peers 3 #RPCs   108 #Ops   50
--- PASS: TestConcurrent4A (0.96s)
=== RUN   TestLeaderFailure4A
Test Leader Failure (reliable network)...
  ... Passed --  time  1.3s #peers 3 #RPCs    34 #Ops    2
--- PASS: TestLeaderFailure4A (1.66s)
=== RUN   TestLeaderPartition4A
Test Leader Partition (reliable network)...
2026/05/08 12:56:16 partition leader 0
  ... Passed --  time  1.9s #peers 3 #RPCs   252 #Ops    2
--- PASS: TestLeaderPartition4A (2.20s)
=== RUN   TestRestartReplay4A
Test Restart (reliable network)...
  ... Passed --  time 15.3s #peers 3 #RPCs   422 #Ops  101
--- PASS: TestRestartReplay4A (15.69s)
=== RUN   TestShutdown4A
Test Shutdown (reliable network)...
  ... Passed --  time 10.0s #peers 3 #RPCs     0 #Ops    0
--- PASS: TestShutdown4A (10.37s)
=== RUN   TestRestartSubmit4A
Test Restart and submit (reliable network)...
  ... Passed --  time 26.1s #peers 3 #RPCs   438 #Ops  102
--- PASS: TestRestartSubmit4A (26.49s)
PASS
ok      6.5840/kvraft1/rsm      60.116s
go build -race -o main/kvraft1d main/kvraft1d.go
cd kvraft1 && go test -v -race -run 4B
=== RUN   TestBasic4B
Test: one client (4B basic) (reliable network)...
  ... Passed --  time  3.1s #peers 5 #RPCs  1330 #Ops  450
--- PASS: TestBasic4B (3.71s)
=== RUN   TestSpeed4B
Test: one client (4B speed) (reliable network)...
2026/05/08 12:57:37 dur 27.374224ms 33.333333ms
2026/05/08 12:57:37 1: 97
2026/05/08 12:57:37 2: 133
2026/05/08 12:57:37 3: 116
2026/05/08 12:57:37 4: 120
2026/05/08 12:57:37 5: 103
2026/05/08 12:57:37 6: 109
2026/05/08 12:57:37 7: 120
2026/05/08 12:57:37 8: 116
2026/05/08 12:57:37 9: 49
2026/05/08 12:57:37 10: 21
2026/05/08 12:57:37 11: 7
2026/05/08 12:57:37 12: 7
2026/05/08 12:57:37 13: 1
2026/05/08 12:57:37 15: 1
  ... Passed --  time 27.6s #peers 3 #RPCs  3509 #Ops 1002
--- PASS: TestSpeed4B (27.90s)
=== RUN   TestConcurrent4B
Test: many clients (4B many clients) (reliable network)...
  ... Passed --  time  3.9s #peers 5 #RPCs  2097 #Ops  698
--- PASS: TestConcurrent4B (4.49s)
=== RUN   TestUnreliable4B
Test: many clients (4B many clients) (unreliable network)...
  ... Passed --  time  4.5s #peers 5 #RPCs  1903 #Ops  470
--- PASS: TestUnreliable4B (5.10s)
=== RUN   TestOnePartition4B
Test: one client (4B progress in majority) (unreliable network)...
  ... Passed --  time  0.8s #peers 5 #RPCs    72 #Ops    4
Test: no progress in minority (4B) (unreliable network)...
  ... Passed --  time  1.5s #peers 5 #RPCs   121 #Ops    7
Test: completion after heal (4B) (unreliable network)...
  ... Passed --  time  1.0s #peers 5 #RPCs    57 #Ops    4
--- PASS: TestOnePartition4B (3.96s)
=== RUN   TestManyPartitionsOneClient4B
Test: partitions, one client (4B partitions, one client) (reliable network)...
  ... Passed --  time 11.5s #peers 5 #RPCs  1645 #Ops  454
--- PASS: TestManyPartitionsOneClient4B (12.11s)
=== RUN   TestManyPartitionsManyClients4B
Test: partitions, many clients (4B partitions, many clients (4B)) (reliable network)...
  ... Passed --  time  9.4s #peers 5 #RPCs  2372 #Ops  766
--- PASS: TestManyPartitionsManyClients4B (9.93s)
=== RUN   TestPersistOneClient4B
Test: restarts, one client (4B restarts, one client 4B ) (reliable network)...
  ... Passed --  time  7.9s #peers 5 #RPCs  1526 #Ops  454
--- PASS: TestPersistOneClient4B (8.42s)
=== RUN   TestPersistConcurrent4B
Test: restarts, many clients (4B restarts, many clients) (reliable network)...
  ... Passed --  time  8.8s #peers 5 #RPCs  2396 #Ops  770
--- PASS: TestPersistConcurrent4B (9.38s)
=== RUN   TestPersistConcurrentUnreliable4B
Test: restarts, many clients (4B restarts, many clients ) (unreliable network)...
  ... Passed --  time  8.8s #peers 5 #RPCs  1870 #Ops  514
--- PASS: TestPersistConcurrentUnreliable4B (9.34s)
=== RUN   TestPersistPartition4B
Test: restarts, partitions, many clients (4B restarts, partitions, many clients) (reliable network)...
  ... Passed --  time 15.0s #peers 5 #RPCs  2729 #Ops  750
--- PASS: TestPersistPartition4B (15.58s)
=== RUN   TestPersistPartitionUnreliable4B
Test: restarts, partitions, many clients (4B restarts, partitions, many clients) (unreliable network)...
  ... Passed --  time 17.3s #peers 5 #RPCs  2481 #Ops  522
--- PASS: TestPersistPartitionUnreliable4B (17.87s)
=== RUN   TestPersistPartitionUnreliableLinearizable4B
Test: restarts, partitions, random keys, many clients (4B restarts, partitions, random keys, many clients) (unreliable network)...
  ... Passed --  time 19.2s #peers 7 #RPCs  4941 #Ops  636
--- PASS: TestPersistPartitionUnreliableLinearizable4B (20.15s)
PASS
ok      6.5840/kvraft1  148.959s
go build -race -o main/kvraft1d main/kvraft1d.go
cd kvraft1 && go test -v -race -run 4C
=== RUN   TestSnapshotRPC4C
Test: snapshots, one client (4C SnapshotsRPC) (reliable network)...
Test: InstallSnapshot RPC (4C) (reliable network)...
  ... Passed --  time  2.1s #peers 3 #RPCs   344 #Ops   72
--- PASS: TestSnapshotRPC4C (2.39s)
=== RUN   TestSnapshotSize4C
Test: snapshots, one client (4C snapshot size is reasonable) (reliable network)...
  ... Passed --  time  4.6s #peers 3 #RPCs  2658 #Ops 1200
--- PASS: TestSnapshotSize4C (5.04s)
=== RUN   TestSpeed4C
Test: snapshots, one client (4C speed) (reliable network)...
2026/05/08 12:59:39 dur 5.473525ms 33.333333ms
2026/05/08 12:59:39 0: 217
2026/05/08 12:59:39 1: 782
2026/05/08 12:59:39 2: 1
  ... Passed --  time  5.7s #peers 3 #RPCs  3267 #Ops 1002
--- PASS: TestSpeed4C (6.05s)
=== RUN   TestSnapshotRecover4C
Test: restarts, snapshots, one client (4C restarts, snapshots, one client) (reliable network)...
  ... Passed --  time  7.8s #peers 5 #RPCs  2283 #Ops  790
--- PASS: TestSnapshotRecover4C (8.32s)
=== RUN   TestSnapshotRecoverManyClients4C
Test: restarts, snapshots, many clients (4C restarts, snapshots, many clients ) (reliable network)...
info: linearizability check timed out, assuming history is ok
info: linearizability check timed out, assuming history is ok
info: linearizability check timed out, assuming history is ok
  ... Passed --  time 14.0s #peers 5 #RPCs  8157 #Ops 2550
--- PASS: TestSnapshotRecoverManyClients4C (14.51s)
=== RUN   TestSnapshotUnreliable4C
Test: snapshots, many clients (4C unreliable net, snapshots, many clients) (unreliable network)...
  ... Passed --  time  4.2s #peers 5 #RPCs  2364 #Ops  646
--- PASS: TestSnapshotUnreliable4C (4.74s)
=== RUN   TestSnapshotUnreliableRecover4C
Test: restarts, snapshots, many clients (4C unreliable net, restarts, snapshots, many clients) (unreliable network)...
  ... Passed --  time  8.8s #peers 5 #RPCs  2218 #Ops  598
--- PASS: TestSnapshotUnreliableRecover4C (9.37s)
=== RUN   TestSnapshotUnreliableRecoverConcurrentPartition4C
Test: restarts, partitions, snapshots, many clients (4C unreliable net, restarts, partitions, snapshots, many clients) (unreliable network)...
  ... Passed --  time 15.2s #peers 5 #RPCs  2408 #Ops  570
--- PASS: TestSnapshotUnreliableRecoverConcurrentPartition4C (15.76s)
=== RUN   TestSnapshotUnreliableRecoverConcurrentPartitionLinearizable4C
Test: restarts, partitions, snapshots, random keys, many clients (4C unreliable net, restarts, partitions, snapshots, random keys, many clients) (unreliable network)...
  ... Passed --  time 16.8s #peers 7 #RPCs  6695 #Ops  880
--- PASS: TestSnapshotUnreliableRecoverConcurrentPartitionLinearizable4C (17.63s)
PASS
ok      6.5840/kvraft1  84.847s

real    4m36.000s
user    5m27.965s
sys     0m44.289s
```

```bash
$ time make raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race
=== RUN   TestInitialElection3A
Test (3A): initial election (reliable network)...
  ... Passed --  time  3.1s #peers 3 #RPCs    50 #Ops    0
--- PASS: TestInitialElection3A (3.47s)
=== RUN   TestReElection3A
Test (3A): election after network failure (reliable network)...
  ... Passed --  time  5.6s #peers 3 #RPCs   126 #Ops    0
--- PASS: TestReElection3A (6.07s)
=== RUN   TestManyElections3A
Test (3A): multiple elections (reliable network)...
  ... Passed --  time  5.5s #peers 7 #RPCs   384 #Ops    0
--- PASS: TestManyElections3A (6.27s)
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  0.7s #peers 3 #RPCs    16 #Ops    3
--- PASS: TestBasicAgree3B (1.06s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  1.6s #peers 3 #RPCs    46 #Ops   11
--- PASS: TestRPCBytes3B (2.01s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  4.5s #peers 3 #RPCs    96 #Ops    3
--- PASS: TestFollowerFailure3B (4.81s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  5.2s #peers 3 #RPCs   158 #Ops    3
--- PASS: TestLeaderFailure3B (5.49s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time  5.7s #peers 3 #RPCs   108 #Ops    7
--- PASS: TestFailAgree3B (6.00s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  3.3s #peers 5 #RPCs   164 #Ops    2
--- PASS: TestFailNoAgree3B (3.90s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  0.5s #peers 3 #RPCs    18 #Ops    0
--- PASS: TestConcurrentStarts3B (0.88s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  4.1s #peers 3 #RPCs   118 #Ops    4
--- PASS: TestRejoin3B (4.45s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
  ... Passed --  time 17.8s #peers 5 #RPCs  2020 #Ops  102
--- PASS: TestBackup3B (18.43s)
=== RUN   TestCount3B
Test (3B): RPC counts aren't too high (reliable network)...
  ... Passed --  time  2.0s #peers 3 #RPCs    54 #Ops    0
--- PASS: TestCount3B (2.39s)
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  3.9s #peers 3 #RPCs    60 #Ops    6
--- PASS: TestPersist13C (4.27s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 15.0s #peers 5 #RPCs   348 #Ops   16
--- PASS: TestPersist23C (15.58s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  1.9s #peers 3 #RPCs    32 #Ops    4
--- PASS: TestPersist33C (2.27s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
2026/05/08 13:05:50 F9asapD3We-kA4mMVkay: dmxsrv.reader: clnt tvLIdZMdyJulOm__TIba ReadCall err read unix /tmp/6.5840-F9asapD3We-kA4mMVkay->@: read: connection reset by peer
  ... Passed --  time 46.2s #peers 5 #RPCs   937 #Ops    2
--- PASS: TestFigure83C (46.79s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time  3.0s #peers 5 #RPCs  1080 #Ops  246
--- PASS: TestUnreliableAgree3C (3.52s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
  ... Passed --  time 50.5s #peers 5 #RPCs 10372 #Ops    2
--- PASS: TestFigure8Unreliable3C (51.09s)
=== RUN   TestReliableChurn3C
Test (3C): churn (reliable network)...
  ... Passed --  time 16.7s #peers 5 #RPCs  3544 #Ops    1
--- PASS: TestReliableChurn3C (17.36s)
=== RUN   TestUnreliableChurn3C
Test (3C): unreliable churn (unreliable network)...
  ... Passed --  time 16.6s #peers 5 #RPCs  3944 #Ops    1
--- PASS: TestUnreliableChurn3C (17.15s)
=== RUN   TestSnapshotBasic3D
Test (3D): snapshots basic (reliable network)...
  ... Passed --  time  4.5s #peers 3 #RPCs   522 #Ops   31
--- PASS: TestSnapshotBasic3D (4.84s)
=== RUN   TestSnapshotInstall3D
Test (3D): install snapshots (disconnect) (reliable network)...
  ... Passed --  time 40.3s #peers 3 #RPCs  1320 #Ops   91
--- PASS: TestSnapshotInstall3D (40.61s)
=== RUN   TestSnapshotInstallUnreliable3D
Test (3D): install snapshots (disconnect) (unreliable network)...
  ... Passed --  time 52.7s #peers 3 #RPCs  1662 #Ops   91
--- PASS: TestSnapshotInstallUnreliable3D (53.06s)
=== RUN   TestSnapshotInstallCrash3D
Test (3D): install snapshots (crash) (reliable network)...
  ... Passed --  time 34.9s #peers 3 #RPCs  1178 #Ops   91
--- PASS: TestSnapshotInstallCrash3D (35.20s)
=== RUN   TestSnapshotInstallUnCrash3D
Test (3D): install snapshots (crash) (unreliable network)...
  ... Passed --  time 45.5s #peers 3 #RPCs  1220 #Ops   91
--- PASS: TestSnapshotInstallUnCrash3D (45.85s)
=== RUN   TestSnapshotAllCrash3D
Test (3D): crash and restart all servers (unreliable network)...
  ... Passed --  time 13.4s #peers 3 #RPCs   306 #Ops   63
--- PASS: TestSnapshotAllCrash3D (13.70s)
=== RUN   TestSnapshotInit3D
Test (3D): snapshot initialization after crash (unreliable network)...
  ... Passed --  time  4.2s #peers 3 #RPCs    82 #Ops   14
--- PASS: TestSnapshotInit3D (4.58s)
PASS
ok      6.5840/raft1    422.161s

real    6m30.346s
user    3m8.253s
sys     0m39.625s
```

### 错误分析

**① 再次运行时 make RUN="-run 4A" rsm1 测试报错**  
2026/05/08 01:01:13 partition leader 1  
Fatal: Dec's in minority completed; Submit returns {}  
`TestLeaderPartition4A` 测试流程：  

1. 向 Leader 提交 100 个 `Dec{}`（并发） 
2. 将 Leader 隔离到 minority 分区  
3. 在 majority 分区中选举新 Leader，提交 `Inc{}`  
4. 检查那 100 个 `Dec{}` 的 Submit 是否在 1 秒内返回  
5. 如果返回了 → 测试失败  

当前代码 Submit 用的是 500ms 固定超时：

```go
case <-time.After(500 * time.Millisecond):
    return rpc.ErrWrongLeader, nil
```

时间线是这样的：  

- t=0ms: 分区，100 个 Submit 启动，每个开始 500ms 超时计时  
- t=10ms: 测试开始 `onePartition`（等待 majority 选举新 Leader）  
- t=~400ms: 选举完成，`onePartition` 返回  
- t=~500ms: 100 个 Submit 全部超时返回 → `done` 通道触发  
- t=~400ms: 进入 `select`，等 1 秒到 t=~1400ms  
- t=~500ms: `done` 在 t=500ms 就触发了，远早于 t=1400ms → **测试失败**  

关键矛盾：**500ms 超时 < 选举时间 + 1 秒等待**，所以测试永远失败  

```bash
$ make RUN="-run 4A" rsm1
go build -race -o main/rsm1d main/rsm1d.go
cd kvraft1/rsm; go test -v -race -run 4A
=== RUN   TestBasic4A
Test RSM basic (reliable network)...
  ... Passed --  time  1.6s #peers 3 #RPCs    42 #Ops   10
--- PASS: TestBasic4A (1.98s)
=== RUN   TestConcurrent4A
Test concurrent submit (reliable network)...
  ... Passed --  time  0.4s #peers 3 #RPCs   106 #Ops   50
--- PASS: TestConcurrent4A (0.84s)
=== RUN   TestLeaderFailure4A
Test Leader Failure (reliable network)...
  ... Passed --  time  1.0s #peers 3 #RPCs    24 #Ops    2
--- PASS: TestLeaderFailure4A (1.35s)
=== RUN   TestLeaderPartition4A
Test Leader Partition (reliable network)...
2026/05/08 01:01:13 partition leader 1
Fatal: Dec's in minority completed; Submit returns {}
        /home/zxc/6.5840/src/kvraft1/rsm/rsm_test.go:131
info: wrote visualization to /tmp/porcupine-4099927106.html
--- FAIL: TestLeaderPartition4A (1.29s)
=== RUN   TestRestartReplay4A
Test Restart (reliable network)...
  ... Passed --  time 15.2s #peers 3 #RPCs   422 #Ops  101
--- PASS: TestRestartReplay4A (15.56s)
=== RUN   TestShutdown4A
Test Shutdown (reliable network)...
  ... Passed --  time 10.1s #peers 3 #RPCs     0 #Ops    0
--- PASS: TestShutdown4A (10.38s)
=== RUN   TestRestartSubmit4A
Test Restart and submit (reliable network)...
2026/05/08 01:01:53 QyPWTohc2rwBjRPzp7XG: dmxsrv.reader: clnt k7tIXNPkYtGQSlj77S83 ReadCall err read unix /tmp/6.5840-QyPWTohc2rwBjRPzp7XG->@: read: connection reset by peer
  ... Passed --  time 26.7s #peers 3 #RPCs   440 #Ops  102
--- PASS: TestRestartSubmit4A (27.03s)
FAIL
exit status 1
FAIL    6.5840/kvraft1/rsm      58.440s
make: *** [Makefile:34: rsm1] Error 1
```

**修复方案**  
	把 rsm.go 中 Submit 固定 500ms 超时改为 **周期性检查 `GetState()`**，测试通过  

```go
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
			if !isLeader{
				rsm.mu.Lock()
				delete(rsm.notifyChans, idx)
				rsm.mu.Unlock()
				return rpc.ErrWrongLeader, nil
			}
		}
	}
}
```

```go
$ make RUN="-run 4A" rsm1
go build -race -o main/rsm1d main/rsm1d.go
cd kvraft1/rsm; go test -v -race -run 4A
=== RUN   TestBasic4A
Test RSM basic (reliable network)...
  ... Passed --  time  1.5s #peers 3 #RPCs    42 #Ops   10
--- PASS: TestBasic4A (1.82s)
=== RUN   TestConcurrent4A
Test concurrent submit (reliable network)...
  ... Passed --  time  0.4s #peers 3 #RPCs   106 #Ops   50
--- PASS: TestConcurrent4A (0.82s)
=== RUN   TestLeaderFailure4A
Test Leader Failure (reliable network)...
  ... Passed --  time  1.1s #peers 3 #RPCs    30 #Ops    2
--- PASS: TestLeaderFailure4A (1.47s)
=== RUN   TestLeaderPartition4A
Test Leader Partition (reliable network)...
2026/05/08 01:16:30 partition leader 0
  ... Passed --  time  2.1s #peers 3 #RPCs   256 #Ops    2
--- PASS: TestLeaderPartition4A (2.45s)
=== RUN   TestRestartReplay4A
Test Restart (reliable network)...
  ... Passed --  time 15.6s #peers 3 #RPCs   420 #Ops  101
--- PASS: TestRestartReplay4A (15.94s)
=== RUN   TestShutdown4A
Test Shutdown (reliable network)...
  ... Passed --  time 10.0s #peers 3 #RPCs     0 #Ops    0
--- PASS: TestShutdown4A (10.36s)
=== RUN   TestRestartSubmit4A
Test Restart and submit (reliable network)...
  ... Passed --  time 26.6s #peers 3 #RPCs   440 #Ops  102
--- PASS: TestRestartSubmit4A (26.94s)
PASS
ok      6.5840/kvraft1/rsm      60.820s
```

**② 整体测试中报错,但是后面多次测试不再报错**  
	可能原因  
	**InstallSnapshot 与 serverTask 的过期 msgs 竞态**  
	在 `serverTask` 中：  

```go
rf.mu.Lock()
msgs := []raftapi.ApplyMsg{}
for rf.commitIndex > rf.lastApplied {
    rf.lastApplied++
    msg.Command = rf.log[rf.lastApplied-rf.X].Command
    msg.CommandIndex = rf.lastApplied
    msgs = append(msgs, msg)
}
rf.mu.Unlock()   // ← 释放锁

// 此时 InstallSnapshot 可能到达，修改 rf.X, rf.lastApplied, rf.commitIndex
// 并发送 SnapshotValid 到 applyCh

for _, msg := range msgs {
    rf.applyCh <- msg  // ← 发送过期的 msgs
}
```

场景：serverTask 构建了索引 101-200 的 msgs，释放锁后 InstallSnapshot(180) 到达更新了状态并发送 SnapshotValid。如果 applyCh 的处理顺序是：  

1. 所有 CommandValid{101..200} 先被 Reader 处理 → kvMap 到了索引 200  
2. SnapshotValid{180} 恢复状态到索引 180 → **丢失了 181-200 的效果！**  
3. 但 lastApplied=200，serverTask 不会重放 181-200 → **kvMap 永久缺少这些条目**  

**为什么测试能通过：** 这个竞态的条件非常苛刻——需要 AppendEntries 的响应在网络不可靠时恰好丢失、且 Go 调度器让 100 个 CommandValid 全部在 SnapshotValid 之前发送。概率极低但理论上确实存在  

```bash
$ make kvraft1
go build -race -o main/kvraft1d main/kvraft1d.go
cd kvraft1 && go test -v -race
=== RUN   TestBasic4B
Test: one client (4B basic) (reliable network)...
  ... Passed --  time  3.1s #peers 5 #RPCs  1473 #Ops  530
--- PASS: TestBasic4B (3.71s)
=== RUN   TestSpeed4B
Test: one client (4B speed) (reliable network)...
2026/05/08 01:26:03 dur 21.483152ms 33.333333ms
2026/05/08 01:26:03 0: 20
2026/05/08 01:26:03 1: 156
2026/05/08 01:26:03 2: 146
2026/05/08 01:26:03 3: 161
2026/05/08 01:26:03 4: 155
2026/05/08 01:26:03 5: 152
2026/05/08 01:26:03 6: 93
2026/05/08 01:26:03 7: 71
2026/05/08 01:26:03 8: 24
2026/05/08 01:26:03 9: 13
2026/05/08 01:26:03 10: 3
2026/05/08 01:26:03 11: 1
2026/05/08 01:26:03 12: 3
2026/05/08 01:26:03 18: 1
2026/05/08 01:26:03 19: 1
  ... Passed --  time 21.8s #peers 3 #RPCs  3568 #Ops 1002
--- PASS: TestSpeed4B (22.14s)
=== RUN   TestConcurrent4B
Test: many clients (4B many clients) (reliable network)...
  ... Passed --  time  3.8s #peers 5 #RPCs  2638 #Ops  794
--- PASS: TestConcurrent4B (4.36s)
=== RUN   TestUnreliable4B
Test: many clients (4B many clients) (unreliable network)...
  ... Passed --  time  3.9s #peers 5 #RPCs  1991 #Ops  538
--- PASS: TestUnreliable4B (4.45s)
=== RUN   TestOnePartition4B
Test: one client (4B progress in majority) (unreliable network)...
  ... Passed --  time  1.1s #peers 5 #RPCs   105 #Ops    4
Test: no progress in minority (4B) (unreliable network)...
  ... Passed --  time  1.4s #peers 5 #RPCs   122 #Ops    7
Test: completion after heal (4B) (unreliable network)...
  ... Passed --  time  1.1s #peers 5 #RPCs    71 #Ops    4
--- PASS: TestOnePartition4B (4.10s)
=== RUN   TestManyPartitionsOneClient4B
Test: partitions, one client (4B partitions, one client) (reliable network)...
  ... Passed --  time 11.5s #peers 5 #RPCs  1786 #Ops  526
--- PASS: TestManyPartitionsOneClient4B (12.08s)
=== RUN   TestManyPartitionsManyClients4B
Test: partitions, many clients (4B partitions, many clients (4B)) (reliable network)...
  ... Passed --  time  9.3s #peers 5 #RPCs  2551 #Ops  814
--- PASS: TestManyPartitionsManyClients4B (9.87s)
=== RUN   TestPersistOneClient4B
Test: restarts, one client (4B restarts, one client 4B ) (reliable network)...
  ... Passed --  time  7.9s #peers 5 #RPCs  1502 #Ops  470
--- PASS: TestPersistOneClient4B (8.42s)
=== RUN   TestPersistConcurrent4B
Test: restarts, many clients (4B restarts, many clients) (reliable network)...
  ... Passed --  time  8.6s #peers 5 #RPCs  3384 #Ops  718
--- PASS: TestPersistConcurrent4B (9.21s)
=== RUN   TestPersistConcurrentUnreliable4B
Test: restarts, many clients (4B restarts, many clients ) (unreliable network)...
  ... Passed --  time  9.3s #peers 5 #RPCs  2036 #Ops  506
--- PASS: TestPersistConcurrentUnreliable4B (9.86s)
=== RUN   TestPersistPartition4B
Test: restarts, partitions, many clients (4B restarts, partitions, many clients) (reliable network)...
  ... Passed --  time 18.4s #peers 5 #RPCs  3179 #Ops  770
--- PASS: TestPersistPartition4B (18.94s)
=== RUN   TestPersistPartitionUnreliable4B
Test: restarts, partitions, many clients (4B restarts, partitions, many clients) (unreliable network)...
  ... Passed --  time 16.2s #peers 5 #RPCs  2358 #Ops  510
--- PASS: TestPersistPartitionUnreliable4B (16.81s)
=== RUN   TestPersistPartitionUnreliableLinearizable4B
Test: restarts, partitions, random keys, many clients (4B restarts, partitions, random keys, many clients) (unreliable network)...
  ... Passed --  time 15.9s #peers 7 #RPCs  4531 #Ops  644
--- PASS: TestPersistPartitionUnreliableLinearizable4B (16.66s)
=== RUN   TestSnapshotRPC4C
Test: snapshots, one client (4C SnapshotsRPC) (reliable network)...
Test: InstallSnapshot RPC (4C) (reliable network)...
  ... Passed --  time  1.8s #peers 3 #RPCs   325 #Ops   72
--- PASS: TestSnapshotRPC4C (2.17s)
=== RUN   TestSnapshotSize4C
Test: snapshots, one client (4C snapshot size is reasonable) (reliable network)...
  ... Passed --  time  4.1s #peers 3 #RPCs  2765 #Ops 1200
--- PASS: TestSnapshotSize4C (4.49s)
=== RUN   TestSpeed4C
Test: snapshots, one client (4C speed) (reliable network)...
2026/05/08 01:27:59 dur 4.722875ms 33.333333ms
2026/05/08 01:27:59 0: 773
2026/05/08 01:27:59 1: 227
  ... Passed --  time  4.9s #peers 3 #RPCs  3272 #Ops 1002
--- PASS: TestSpeed4C (5.28s)
=== RUN   TestSnapshotRecover4C
Test: restarts, snapshots, one client (4C restarts, snapshots, one client) (reliable network)...
  ... Passed --  time  7.8s #peers 5 #RPCs  2601 #Ops  914
--- PASS: TestSnapshotRecover4C (8.33s)
=== RUN   TestSnapshotRecoverManyClients4C
Test: restarts, snapshots, many clients (4C restarts, snapshots, many clients ) (reliable network)...
info: linearizability check timed out, assuming history is ok
info: linearizability check timed out, assuming history is ok
info: linearizability check timed out, assuming history is ok
  ... Passed --  time 13.3s #peers 5 #RPCs  8594 #Ops 2722
--- PASS: TestSnapshotRecoverManyClients4C (13.88s)
=== RUN   TestSnapshotUnreliable4C
Test: snapshots, many clients (4C unreliable net, snapshots, many clients) (unreliable network)...
  ... Passed --  time  3.6s #peers 5 #RPCs  2275 #Ops  642
--- PASS: TestSnapshotUnreliable4C (4.27s)
=== RUN   TestSnapshotUnreliableRecover4C
Test: restarts, snapshots, many clients (4C unreliable net, restarts, snapshots, many clients) (unreliable network)...
  ... Passed --  time  8.7s #peers 5 #RPCs  2346 #Ops  654
--- PASS: TestSnapshotUnreliableRecover4C (9.26s)
=== RUN   TestSnapshotUnreliableRecoverConcurrentPartition4C
Test: restarts, partitions, snapshots, many clients (4C unreliable net, restarts, partitions, snapshots, many clients) (unreliable network)...
  ... Passed --  time 18.3s #peers 5 #RPCs  2766 #Ops  630
--- PASS: TestSnapshotUnreliableRecoverConcurrentPartition4C (18.86s)
=== RUN   TestSnapshotUnreliableRecoverConcurrentPartitionLinearizable4C
Test: restarts, partitions, snapshots, random keys, many clients (4C unreliable net, restarts, partitions, snapshots, random keys, many clients) (unreliable network)...
info: wrote history visualization to /tmp/porcupine-2956986391.html
    porcupine.go:113: history is not linearizable
--- FAIL: TestSnapshotUnreliableRecoverConcurrentPartitionLinearizable4C (15.61s)
FAIL
exit status 1
FAIL    6.5840/kvraft1  222.803s
make: *** [Makefile:23: kvraft1] Error 1
```

**修复方案**  
	在 `rsm.go` 的 Reader 中，跟踪最近的快照索引，跳过已被快照覆盖的旧 CommandValid 消息  

```go
func (rsm *RSM) Reader() {
	var lastSnapshotIndex int  // 跟踪最近的快照索引
	for true {
		msg := <-rsm.applyCh
		if msg.CommandValid == true {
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
				if rsm.maxraftstate != -1&& rsm.maxraftstate < rsm.rf.PersistBytes(){
					snapShot := rsm.sm.Snapshot()
					// log.Printf("server %d rsm.maxraftstate %d rsm.rf.PersistBytes() %d", rsm.me, rsm.maxraftstate, rsm.rf.PersistBytes())
					rsm.rf.Snapshot(msg.CommandIndex, snapShot)
					// log.Printf("server %d rsm.maxraftstate %d rsm.rf.PersistBytes() %d", rsm.me, rsm.maxraftstate, rsm.rf.PersistBytes())
				}
			}
			rsm.mu.Unlock()
		}else if msg.SnapshotValid == true {
			// log.Printf("server %d restore snapShot", rsm.me)
			rsm.sm.Restore(msg.Snapshot)
			lastSnapshotIndex = msg.SnapshotIndex // ← 更新快照索引
		}

	}
}
```

此外，在 `raft.go` 的 `InstallSnapshot` 中增加 `applyCond.Broadcast()` 确保 serverTask 被及时唤醒：  
	当 InstallSnapshot 更新 `commitIndex` 后，如果快照之后还有需要应用的条目，serverTask 不会立即唤醒，要等到下一个 AppendEntries 心跳  

```go
func (rf *Raft) InstallSnapshot(args *InstallSnapshotArgs, reply *InstallSnapshotReply) {
	rf.mu.Lock()
	// 任期（Term）检查
	if args.Term < rf.currentTerm {
		// Reply immediately if term < currentTerm
		// 当前服务器 Term 更大, 返回 Term
		reply.Term = rf.currentTerm
		rf.mu.Unlock()
		return
	} else if args.Term >= rf.currentTerm {
		// 只有在 Term 合法时，才承认这是合法的 Leader 并重置定时器
		// 更新任期并确保自己转为 Follower
		rf.lastHeartbeat = time.Now()
		rf.state = 2
		// Raft 规定 votedFor 只有在任期增加（Term Increase）时才能重置为 -1
		if args.Term > rf.currentTerm {
			rf.votedFor = -1
			rf.currentTerm = args.Term
			// rf.persist()	// 最后统一persist
		}
		reply.Term = rf.currentTerm
	}
	// 过时的 snapshot
	if args.LastIncludeIndex <= rf.X {
		rf.persist()
		rf.mu.Unlock()
		return
	}
	// Write data into snapshot file
	// Save snapshot file, discard any existing or partial snapshot with a smaller index
	rf.snapShot = args.Data
	rf.lastApplied = max(rf.lastApplied, args.LastIncludeIndex)
	rf.commitIndex = max(rf.commitIndex, args.LastIncludeIndex)
	// rf.persist()	// 最后统一persist
	// DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
	// If existing log entry has same index and term as snapshot’s last included entry, retain log entries following it and reply
	for idx := 0; idx < len(rf.log); idx++ {
		if idx+rf.X == args.LastIncludeIndex && rf.log[idx].Term == args.LastIncludedTerm {
			rf.X = rf.X + idx
			// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
			tmp := make([]LogEntry, len(rf.log)-idx+1)
			// index 0 是 Dummy Entry
			copy(tmp, rf.log[idx:])
			rf.log = tmp
			rf.persist()
			// When a follower's Raft code receives an InstallSnapshot RPC, it can use the applyCh to send the snapshot to the service in an ApplyMsg. The ApplyMsg struct definition in raftapi/raftapi.go already contains the fields you will need (and which the tester expects). Take care that these snapshots only advance the service's state, and don't cause it to move backwards
			// 构造一个特殊的 ApplyMsg
			msg := raftapi.ApplyMsg{
				SnapshotValid: true,                  // 告诉测试框架：这是一个快照，不是普通日志
				Snapshot:      args.Data,             // 这里的 Data 是 Leader 发来的快照原始字节
				SnapshotIndex: args.LastIncludeIndex, // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
				SnapshotTerm:  args.LastIncludedTerm,
			}
			rf.applyCond.Broadcast()
			rf.mu.Unlock()
			rf.applyCh <- msg
			// DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
			return
		}
	}
	// Discard the entire log
	rf.X = args.LastIncludeIndex
	// Raft must discard old log entries in a way that allows the Go garbage collector to free and re-use the memory; this requires that there be no reachable references (pointers) to the discarded log entries
	tmp := make([]LogEntry, 1)
	// index 0 是 Dummy Entry
	copy(tmp, rf.log[len(rf.log)-1:])
	rf.log = tmp
	rf.persist()
	// When a follower's Raft code receives an InstallSnapshot RPC, it can use the applyCh to send the snapshot to the service in an ApplyMsg. The ApplyMsg struct definition in raftapi/raftapi.go already contains the fields you will need (and which the tester expects). Take care that these snapshots only advance the service's state, and don't cause it to move backwards
	// 构造一个特殊的 ApplyMsg
	msg := raftapi.ApplyMsg{
		SnapshotValid: true,                  // 告诉测试框架：这是一个快照，不是普通日志
		Snapshot:      args.Data,             // 这里的 Data 是 Leader 发来的快照原始字节
		SnapshotIndex: args.LastIncludeIndex, // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
		SnapshotTerm:  args.LastIncludedTerm,
	}
	rf.applyCond.Broadcast()
	rf.mu.Unlock()
	rf.applyCh <- msg
	// DPrintf("InstallSnapshot: server %d LastIncludeIndex %d X %d", rf.me, args.LastIncludeIndex, rf.X)
}
```

