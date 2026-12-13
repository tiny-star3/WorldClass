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
		// DPrintf("Snapshot: server %d index %d", rf.me, index)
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

	// 读取 snapShot 并应用
	// 先读取 snapshot 再读取 log, 因为 log 中包含 shard 操作
	rf.snapShot = persister.ReadSnapshot()
	if len(rf.snapShot) > 0 {
		// 构造一个特殊的 ApplyMsg
		msg := raftapi.ApplyMsg{
			SnapshotValid: true,        // 告诉测试框架：这是一个快照，不是普通日志
			Snapshot:      rf.snapShot, // 这里的 Data 是 Leader 发来的快照原始字节
			SnapshotIndex: rf.X,        // 告诉测试框架：现在进度直接跳到 LastIncludeIndex
			SnapshotTerm:  rf.log[0].Term,
		}
		DPrintf("server %d read snapshot", rf.me)
		go func() {
			rf.applyCh <- msg
		}()
		DPrintf("server %d read snapshot", rf.me)
	}

	// log.Printf("server %d restart", me)
	// for i := range rf.log{
	// 	log.Printf("server %v log %v idx %v", me, rf.log[i], i)
	// }
	// log.Printf("X %v", rf.X)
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
