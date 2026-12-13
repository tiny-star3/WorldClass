# Lab 3: Raft

**实验原址**：[6.5840 Lab 3: Raft](https://pdos.csail.mit.edu/6.824/labs/lab-raft1.html)  
非常感谢老师的付出和开源，以下是作业介绍和我的实现(特别感谢 Google AI Studio 和 Gemini 提供远程指导😝)   

## Part 3A: leader election

### 通过测试代码

```go
package raft

// The file ../raftapi/raftapi.go defines the interface that raft must
// expose to servers (or the tester), but see comments below for each
// of these functions for more details.
//
// In addition,  Make() creates a new raft peer that implements the
// raft interface.

import (
	//	"bytes"
	"math/rand"
	"sync"
	"time"

	//	"6.5840/labgob"
	"6.5840/labrpc"
	"6.5840/raftapi"
	tester "6.5840/tester1"
)

// A Go object implementing a single Raft peer.
type Raft struct {
	mu        sync.Mutex          // Lock to protect shared access to this peer's state
	peers     []*labrpc.ClientEnd // RPC end points of all peers
	persister *tester.Persister   // Object to hold this peer's persisted state
	me        int                 // this peer's index into peers[]

	// Your data here (3A, 3B, 3C).
	// Look at the paper's Figure 2 for a description of what
	// state a Raft server must maintain.
	currentTerm int
	votedFor    int
	log         []struct {
		command any
		term    int
	}

	commitIndex int
	lastApplied int

	nextIndex  []int
	matchIndex []int

	// 0 表示 Follower, 1 表示 Candidate, 2 表示 Leader
	state int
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
	isleader = (rf.state == 2)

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

}

// example RequestVote RPC arguments structure.
// field names must start with capital letters!
type RequestVoteArgs struct {
	// Your data here (3A, 3B).
	Term         int
	CandidateId  int
	LastLogIndex int
	LastLogTerm  int
}

// example RequestVote RPC reply structure.
// field names must start with capital letters!
type RequestVoteReply struct {
	// Your data here (3A).
	Term        int
	VoteGranted bool
}

// example RequestVote RPC handler.
func (rf *Raft) RequestVote(args *RequestVoteArgs, reply *RequestVoteReply) {
	// Your code here (3A, 3B).
	rf.mu.Lock()
	DPrintf("server %d vote for %d", rf.me, rf.votedFor)
	if args.Term < rf.currentTerm {
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
	} else if (rf.votedFor == -1 || rf.votedFor == args.CandidateId) && (len(rf.log)-1 <= args.LastLogIndex || (len(rf.log) > 0 && rf.log[len(rf.log)-1].term <= args.LastLogTerm)) {
		DPrintf("server %d vote for %d", rf.me, rf.votedFor)
		reply.VoteGranted = true
		rf.currentTerm = args.Term
		rf.votedFor = args.CandidateId
		rf.state = 0
	} else {
		reply.VoteGranted = false
		rf.currentTerm = args.Term
	}
	rf.mu.Unlock()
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
	Term         int
	LeaderId     int
	PrevLogIndex int
	PreLogTerm   int
	Entries      []struct {
		Command any
		Term    int
	}
	LeaderCommit int
}

type AppendEntriesReply struct {
	Term    int
	Success bool
}

func (rf *Raft) AppendEntries(args *AppendEntriesArgs, reply *AppendEntriesReply) {
	rf.mu.Lock()
	defer rf.mu.Unlock()
	DPrintf("LeaderId %d   server %d term %d   args.Term %d", args.LeaderId, rf.me, rf.currentTerm, args.Term)
	if args.Term < rf.currentTerm {
		reply.Success = false
		reply.Term = rf.currentTerm
	} else {
		rf.votedFor = args.LeaderId
		rf.currentTerm = args.Term
		rf.state = 0
		reply.Success = true
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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

	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.
		rf.mu.Lock()
		// Candidate，开始选举
		if rf.state == 1 {
			rf.currentTerm += 1
			rf.votedFor = rf.me
			count := 1
			DPrintf("term %d server %d election", rf.currentTerm, rf.me)
			args := new(RequestVoteArgs)
			args.Term = rf.currentTerm
			args.CandidateId = rf.me
			args.LastLogIndex = len(rf.log) - 1
			if len(rf.log) > 0 {
				args.LastLogTerm = rf.log[len(rf.log)-1].term
			} else {
				args.LastLogTerm = -1
			}
			for idx := range rf.peers {
				if idx == rf.me {
					continue
				}
				go func(target int) {
					reply := new(RequestVoteReply)
					ok := rf.sendRequestVote(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					if ok == true {
						if reply.VoteGranted == true {
							DPrintf("server %d vote for server %d", target, rf.me)
							count++
							// leader
							if rf.state == 1 && count > len(rf.peers)/2 {
								DPrintf("term %d server %d Leader", rf.currentTerm, rf.me)
								rf.state = 2
								go rf.heartbeat()
							}
						} else if rf.currentTerm < reply.Term {
							rf.currentTerm = reply.Term
							rf.state = 0
							rf.votedFor = -1
						}
					}
				}(idx)
			}
		}
		// 除了领导者之外其余服务器变成未投票
		if rf.state != 2 {
			rf.state = 1
			rf.votedFor = -1
		}
		rf.mu.Unlock()
		// pause for a random amount of time between 50 and 350
		// milliseconds.
		ms := 600 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) heartbeat() {
	for true {
		rf.mu.Lock()
		// 不是领导者，退出
		if rf.state != 2 {
			rf.mu.Unlock()
			return
		}
		// DPrintf("hearbeat server %d", rf.me)
		// 检查法定人数（Check Quorum）
		args := new(AppendEntriesArgs)
		args.Term = rf.currentTerm
		args.LeaderId = rf.me
		for idx := range rf.peers {
			if idx == rf.me {
				continue
			}
			go func(target int) {
				reply := new(AppendEntriesReply)
				ok := rf.sendAppendEntries(target, args, reply)
				rf.mu.Lock()
				defer rf.mu.Unlock()
				if ok == true {
					if reply.Success == false && rf.currentTerm < reply.Term {
						rf.votedFor = -1
						rf.currentTerm = reply.Term
						rf.state = 0
					}
				}
			}(idx)
		}
		rf.mu.Unlock()
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次
		s := 300
		time.Sleep(time.Duration(s) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	rf.votedFor = -1
	rf.state = 0
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())

	// start ticker goroutine to start elections
	go rf.ticker()

	return rf
}
```

```bash
$ make RUN="-run 3A" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3A
=== RUN   TestInitialElection3A
Test (3A): initial election (reliable network)...
  ... Passed --  time  3.6s #peers 3 #RPCs    22 #Ops    0
--- PASS: TestInitialElection3A (3.91s)
=== RUN   TestReElection3A
Test (3A): election after network failure (reliable network)...
  ... Passed --  time  6.0s #peers 3 #RPCs    60 #Ops    0
--- PASS: TestReElection3A (6.35s)
=== RUN   TestManyElections3A
Test (3A): multiple elections (reliable network)...
  ... Passed --  time  8.2s #peers 7 #RPCs   336 #Ops    0
--- PASS: TestManyElections3A (8.99s)
PASS
ok      6.5840/raft1    20.266s
```

去掉 state, 使用 votedfor 来区分状态，并加入注释  

```go
package raft

// The file ../raftapi/raftapi.go defines the interface that raft must
// expose to servers (or the tester), but see comments below for each
// of these functions for more details.
//
// In addition,  Make() creates a new raft peer that implements the
// raft interface.

import (
	//	"bytes"
	"math/rand"
	"sync"
	"time"

	//	"6.5840/labgob"
	"6.5840/labrpc"
	"6.5840/raftapi"
	tester "6.5840/tester1"
)

// A Go object implementing a single Raft peer.
type Raft struct {
	mu        sync.Mutex          // Lock to protect shared access to this peer's state
	peers     []*labrpc.ClientEnd // RPC end points of all peers
	persister *tester.Persister   // Object to hold this peer's persisted state
	me        int                 // this peer's index into peers[]

	// Your data here (3A, 3B, 3C).
	// Look at the paper's Figure 2 for a description of what
	// state a Raft server must maintain.
	currentTerm int
	// -2表示Candidate, -1表示未投票的Follower, >0 && !=me 投票的Follower, ==me表示Leader
	votedFor int
	log      []struct {
		command any
		term    int
	}

	commitIndex int
	lastApplied int

	nextIndex  []int
	matchIndex []int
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
	isleader = (rf.votedFor == rf.me)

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

}

// example RequestVote RPC arguments structure.
// field names must start with capital letters!
type RequestVoteArgs struct {
	// Your data here (3A, 3B).
	Term         int
	CandidateId  int
	LastLogIndex int
	LastLogTerm  int
}

// example RequestVote RPC reply structure.
// field names must start with capital letters!
type RequestVoteReply struct {
	// Your data here (3A).
	Term        int
	VoteGranted bool
}

// example RequestVote RPC handler.
func (rf *Raft) RequestVote(args *RequestVoteArgs, reply *RequestVoteReply) {
	// Your code here (3A, 3B).
	rf.mu.Lock()
	DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
	} else if (rf.votedFor < 0 || rf.votedFor == args.CandidateId) && (len(rf.log)-1 <= args.LastLogIndex || (len(rf.log) > 0 && rf.log[len(rf.log)-1].term <= args.LastLogTerm)) {
		// 当前服务器 Term 小，且未投票，且日志不新于 Candidate, 则投票
		reply.VoteGranted = true
		rf.currentTerm = args.Term
		rf.votedFor = args.CandidateId
		DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	} else {
		// 当前服务器日志更新或者已经投票，则不投票，更新自己的 Term
		reply.VoteGranted = false
		rf.currentTerm = args.Term
	}
	rf.mu.Unlock()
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
	Term         int
	LeaderId     int
	PrevLogIndex int
	PreLogTerm   int
	Entries      []struct {
		Command any
		Term    int
	}
	LeaderCommit int
}

type AppendEntriesReply struct {
	Term    int
	Success bool
}

func (rf *Raft) AppendEntries(args *AppendEntriesArgs, reply *AppendEntriesReply) {
	rf.mu.Lock()
	defer rf.mu.Unlock()
	DPrintf("LeaderId %d   server %d term %d   args.Term %d", args.LeaderId, rf.me, rf.currentTerm, args.Term)
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大, 返回 Term
		reply.Success = false
		reply.Term = rf.currentTerm
	} else {
		// 接受 heartbeat，不开启 election
		rf.votedFor = args.LeaderId
		rf.currentTerm = args.Term
		reply.Success = true
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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

	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.
		rf.mu.Lock()
		// 没有接收到 heartbeat, 变成 Candidate
		if rf.votedFor == -1 {
			rf.votedFor = -2
		}
		// Candidate，开始选举
		if rf.votedFor == -2 {
			// term + 1 开启 election
			rf.currentTerm += 1
			// 统计获得票数
			count := 1
			DPrintf("term %d server %d election", rf.currentTerm, rf.me)
			args := new(RequestVoteArgs)
			args.Term = rf.currentTerm
			args.CandidateId = rf.me
			args.LastLogIndex = len(rf.log) - 1
			if len(rf.log) > 0 {
				args.LastLogTerm = rf.log[len(rf.log)-1].term
			} else {
				args.LastLogTerm = -1
			}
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
						if reply.VoteGranted == true {
							// 获得投票
							count++
							DPrintf("%d", rf.votedFor)
							// 如果当前还是 Candidate, 且获得大多数投票，则成为领导者，启动 heartbeat
							if rf.votedFor == -2 && count > len(rf.peers)/2 {
								DPrintf("term %d server %d Leader", rf.currentTerm, rf.me)
								rf.votedFor = rf.me
								go rf.heartbeat()
							}
						} else if rf.currentTerm < reply.Term {
							// 发现 Term 比自己更大的，转变为 Follower
							DPrintf("server %d become Follower", rf.me)
							rf.currentTerm = reply.Term
							rf.votedFor = -1
						}
					}
				}(idx)
			}
		}
		// 除了 Leader 之外其余 Follower 服务器变成未投票
		if rf.votedFor >= 0 && rf.votedFor != rf.me {
			rf.votedFor = -1
		}
		rf.mu.Unlock()
		// pause for a random amount of time between 50 and 350
		// milliseconds.
		// 暂停 600 到 900 ms, 等待超时
		ms := 600 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) heartbeat() {
	for true {
		rf.mu.Lock()
		// 不是领导者，退出
		if rf.votedFor != rf.me {
			rf.mu.Unlock()
			return
		}
		// DPrintf("hearbeat server %d", rf.me)
		// 检查法定人数（Check Quorum）
		args := new(AppendEntriesArgs)
		args.Term = rf.currentTerm
		args.LeaderId = rf.me
		// 创建协程并发处理 hearbeat，不等待返回
		for idx := range rf.peers {
			if idx == rf.me {
				continue
			}
			go func(target int) {
				reply := new(AppendEntriesReply)
				ok := rf.sendAppendEntries(target, args, reply)
				rf.mu.Lock()
				defer rf.mu.Unlock()
				if ok == true {
					// 发现 Term 比自己更大的，转变为 Follower
					if reply.Success == false && rf.currentTerm < reply.Term {
						rf.votedFor = -1
						rf.currentTerm = reply.Term
					}
				}
			}(idx)
		}
		rf.mu.Unlock()
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次
		// 暂停 300 ms, 等待超时
		ms := 300
		time.Sleep(time.Duration(ms) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())

	// start ticker goroutine to start elections
	go rf.ticker()

	return rf
}

```

```bash
$ make RUN="-run 3A" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3A
=== RUN   TestInitialElection3A
Test (3A): initial election (reliable network)...
  ... Passed --  time  3.6s #peers 3 #RPCs    24 #Ops    0
--- PASS: TestInitialElection3A (3.92s)
=== RUN   TestReElection3A
Test (3A): election after network failure (reliable network)...
  ... Passed --  time  6.1s #peers 3 #RPCs    60 #Ops    0
--- PASS: TestReElection3A (6.41s)
=== RUN   TestManyElections3A
Test (3A): multiple elections (reliable network)...
  ... Passed --  time  6.6s #peers 7 #RPCs   276 #Ops    0
--- PASS: TestManyElections3A (7.37s)
PASS
ok      6.5840/raft1    18.720s
```

## Part 3B: log

### 通过测试代码(连续三十次测试都通过)

```go
package raft

// The file ../raftapi/raftapi.go defines the interface that raft must
// expose to servers (or the tester), but see comments below for each
// of these functions for more details.
//
// In addition,  Make() creates a new raft peer that implements the
// raft interface.

import (
	//	"bytes"

	"math/rand"
	"sync"
	"time"

	//	"6.5840/labgob"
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
	// -2表示Candidate, -1表示未投票的Follower, >0 && !=me 投票的Follower, ==me表示Leader
	// candidateId that received vote in current term (or null if none)
	votedFor int
	// log entries; each entry contains command for state machine, and term when entry was received by leader (first index is 1)
	log []LogEntry

	// index of highest log entry known to be committed (initialized to 0, increases monotonically)
	commitIndex int
	// index of highest log entry applied to state machine (initialized to 0, increases monotonically)
	lastApplied int

	// for each server, index of the next log entry to send to that server (initialized to leader last log index + 1)
	nextIndex []int
	// for each server, index of highest log entry known to be replicated on server (initialized to 0, increases monotonically)
	matchIndex []int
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
	isleader = (rf.votedFor == rf.me)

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
	DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	// 任期检查（门槛检查）
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
		return
	} else if args.Term > rf.currentTerm {
		// 遇到 Term 比自己大的，转变为 Follower
		rf.votedFor = -1
		rf.currentTerm = args.Term
	}
	// 投票资格检查（槽位检查）
	if rf.votedFor == -1 || rf.votedFor == args.CandidateId {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1 <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}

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
	// so follower can redirect clients
	LeaderId int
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
	} else if args.Term > rf.currentTerm {
		// 更新任期并确保自己转为 Follower
		rf.votedFor = -1
		rf.currentTerm = args.Term
	}
	// 日志一致性检查
	if args.PrevLogIndex >= len(rf.log) || (args.PrevLogIndex < len(rf.log) && rf.log[args.PrevLogIndex].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log) {
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
			idx := args.PrevLogIndex
			for rf.log[idx].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log)
		}
		return
	}
	// 解决冲突, 追加新日志
	DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
	DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex].Term, args.PreLogTerm)
	reply.Success = true
	rf.votedFor = args.LeaderId
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log) && rf.log[index+args.PrevLogIndex+1].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1] // 发现冲突，截断
		}
		if index+args.PrevLogIndex+1 >= len(rf.log) {
			rf.log = append(rf.log, entry)
		}
	}
	// 更新提交索引
	// If leaderCommit > commitIndex, set commitIndex = min(leaderCommit, index of last new entry)
	if args.LeaderCommit > rf.commitIndex {
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)-1)
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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
	isLeader = (rf.votedFor == rf.me)
	term = rf.currentTerm
	if isLeader == true {
		entry := LogEntry{
			Command: command,
			Term:    rf.currentTerm,
		}
		rf.log = append(rf.log, entry)
		// 同步更新自己的 matchIndex
		rf.matchIndex[rf.me] = len(rf.log) - 1
		index = len(rf.log) - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d", rf.currentTerm, rf.me, command, index)
	}
	// DPrintf("Start Follower %d Command %d", rf.me, command)
	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.
		rf.mu.Lock()
		// 没有接收到 heartbeat, 变成 Candidate
		if rf.votedFor == -1 {
			rf.votedFor = -2
		}
		// Candidate，开始选举
		if rf.votedFor == -2 {
			// term + 1 开启 election
			rf.currentTerm += 1
			// 统计获得票数
			count := 1
			DPrintf("Term %d server %d election", rf.currentTerm, rf.me)
			args := new(RequestVoteArgs)
			args.Term = rf.currentTerm
			args.CandidateId = rf.me
			args.LastLogIndex = len(rf.log) - 1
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
						if reply.VoteGranted == true {
							// 获得投票
							count++
							// DPrintf("%d", rf.votedFor)
							// 如果当前还是 Candidate, 且获得大多数投票，则成为领导者，启动 heartbeat
							if rf.votedFor == -2 && count > len(rf.peers)/2 {
								DPrintf("Term %d server %d Leader", rf.currentTerm, rf.me)
								rf.votedFor = rf.me
								for idx := range rf.peers {
									rf.nextIndex[idx] = len(rf.log)
									rf.matchIndex[idx] = 0
								}
								// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
								rf.matchIndex[rf.me] = len(rf.log) - 1
								go rf.heartbeat()
							}
						} else if rf.currentTerm < reply.Term {
							// 发现 Term 比自己更大的，转变为 Follower
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							// DPrintf("server %d become Follower", rf.me)
							rf.currentTerm = reply.Term
							rf.votedFor = -1
						}
					}
				}(idx)
			}
		}
		// 除了 Leader 之外其余 Follower 服务器变成未投票
		if rf.votedFor >= 0 && rf.votedFor != rf.me {
			rf.votedFor = -1
		}
		rf.mu.Unlock()
		// pause for a random amount of time between 50 and 350
		// milliseconds.
		// 暂停 300 到 600 ms, 等待超时
		ms := 300 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) heartbeat() {
	for true {
		rf.mu.Lock()
		// 不是领导者，退出
		if rf.votedFor != rf.me {
			rf.mu.Unlock()
			return
		}
		// DPrintf("hearbeat server %d", rf.me)
		// 检查法定人数（Check Quorum）

		// 创建协程并发处理 hearbeat，不等待返回
		for idx := range rf.peers {
			if idx == rf.me {
				continue
			}
			args := new(AppendEntriesArgs)
			args.Term = rf.currentTerm
			args.LeaderId = rf.me
			args.LeaderCommit = rf.commitIndex
			args.PrevLogIndex = rf.nextIndex[idx] - 1
			args.PreLogTerm = rf.log[args.PrevLogIndex].Term
			// AppendEntries, 否则 heartbeat
			if len(rf.log)-1 >= rf.nextIndex[idx] {
				// Follower 的 log 和自己不符合，发送 Leader 的 log
				for jdx := rf.nextIndex[idx]; jdx < len(rf.log); jdx++ {
					args.Entries = append(args.Entries, rf.log[jdx])
				}
			}
			go func(target int) {
				reply := new(AppendEntriesReply)
				ok := rf.sendAppendEntries(target, args, reply)
				rf.mu.Lock()
				defer rf.mu.Unlock()
				// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
				if ok == true {
					// 发现 Term 比自己更大的，转变为 Follower
					if rf.currentTerm < reply.Term {
						// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
						rf.votedFor = -1
						rf.currentTerm = reply.Term
						return
					} else if reply.Success == false && rf.currentTerm >= reply.Term {
						if reply.ConflictingEntryTerm != -1 {
							if rf.log[reply.FirstIndex].Term == reply.ConflictingEntryTerm {
								rf.nextIndex[target] = reply.FirstIndex
							} else {
								idx := reply.FirstIndex
								for rf.log[idx].Term == rf.log[reply.FirstIndex].Term {
									idx--
								}
								rf.nextIndex[target] = idx + 1
							}
						} else {
							rf.nextIndex[target] = reply.FirstIndex
						}
					} else if reply.Success == true {
						DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
						// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
						// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
						rf.nextIndex[target] = args.PrevLogIndex + len(args.Entries) + 1
						rf.matchIndex[target] = args.PrevLogIndex + len(args.Entries)
						return
					}
				}
			}(idx)
		}
		rf.mu.Unlock()
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次
		// 暂停 150 ms, 等待超时
		ms := 150
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) server_task(applyCh chan raftapi.ApplyMsg) {
	for true {
		rf.mu.Lock()
		if rf.votedFor == rf.me {
			for i := len(rf.log) - 1; i > rf.commitIndex; i-- {
				count := 0
				for j := range rf.peers {
					if rf.matchIndex[j] >= i {
						count++
					}
				}
				if count > len(rf.peers)/2 && rf.log[i].Term == rf.currentTerm {
					rf.commitIndex = i
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
				}
			}
		}
		// All Servers:
		// If commitIndex > lastApplied: increment lastApplied, apply log[lastApplied] to state machine
		msgs := []raftapi.ApplyMsg{}
		for rf.commitIndex > rf.lastApplied {
			rf.lastApplied++
			var msg raftapi.ApplyMsg
			msg.CommandValid = true
			// 只放 Command
			msg.Command = rf.log[rf.lastApplied].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			applyCh <- msg
		}
		ms := 150
		time.Sleep(time.Duration(ms) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	// The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
	rf.log = append(rf.log, LogEntry{
		Term: 0,
	})
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log)
		rf.matchIndex[i] = 0
	}
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())

	// start ticker goroutine to start elections
	go rf.ticker()

	go rf.server_task(applyCh)

	return rf
}

```

```go
$ make RUN="-run 3B" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3B
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  1.4s #peers 3 #RPCs    20 #Ops    3
--- PASS: TestBasicAgree3B (1.71s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  4.2s #peers 3 #RPCs    54 #Ops   11
--- PASS: TestRPCBytes3B (4.57s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  5.5s #peers 3 #RPCs    96 #Ops    3
--- PASS: TestFollowerFailure3B (5.81s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  5.9s #peers 3 #RPCs   140 #Ops    3
--- PASS: TestLeaderFailure3B (6.24s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time  6.8s #peers 3 #RPCs   100 #Ops    7
--- PASS: TestFailAgree3B (7.13s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  3.9s #peers 5 #RPCs   148 #Ops    2
--- PASS: TestFailNoAgree3B (4.42s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  1.1s #peers 3 #RPCs    16 #Ops    0
--- PASS: TestConcurrentStarts3B (1.45s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  5.0s #peers 3 #RPCs   114 #Ops    4
--- PASS: TestRejoin3B (5.31s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
  ... Passed --  time 39.4s #peers 5 #RPCs  2380 #Ops  102
--- PASS: TestBackup3B (39.97s)
=== RUN   TestCount3B
Test (3B): RPC counts aren't too high (reliable network)...
  ... Passed --  time  2.7s #peers 3 #RPCs    36 #Ops    0
--- PASS: TestCount3B (3.03s)
PASS
ok      6.5840/raft1    80.670s
```

### 错误分析

神奇，我之前在 heartbeat 函数中，先进行 hearbeat，然后再进行 AppendEntries，测试偶尔不通过，但是将两个放一起，分情况进行 heartbeat 或者 AppendEntries 测试就通过了，没有再出现不通过，连续进行三十次运行测试都通过  

错误案列：在 heartbeat 函数中，先进行 hearbeat，然后再进行 AppendEntries，测试偶尔不通过  

```go
package raft

// The file ../raftapi/raftapi.go defines the interface that raft must
// expose to servers (or the tester), but see comments below for each
// of these functions for more details.
//
// In addition,  Make() creates a new raft peer that implements the
// raft interface.

import (
	//	"bytes"

	"math/rand"
	"sync"
	"time"

	//	"6.5840/labgob"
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
	// -2表示Candidate, -1表示未投票的Follower, >0 && !=me 投票的Follower, ==me表示Leader
	// candidateId that received vote in current term (or null if none)
	votedFor int
	// log entries; each entry contains command for state machine, and term when entry was received by leader (first index is 1)
	log []LogEntry

	// index of highest log entry known to be committed (initialized to 0, increases monotonically)
	commitIndex int
	// index of highest log entry applied to state machine (initialized to 0, increases monotonically)
	lastApplied int

	// for each server, index of the next log entry to send to that server (initialized to leader last log index + 1)
	nextIndex []int
	// for each server, index of highest log entry known to be replicated on server (initialized to 0, increases monotonically)
	matchIndex []int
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
	isleader = (rf.votedFor == rf.me)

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
	DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	// 任期检查（门槛检查）
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
		return
	} else if args.Term > rf.currentTerm {
		// 遇到 Term 比自己大的，转变为 Follower
		rf.votedFor = -1
		rf.currentTerm = args.Term
	}
	// 投票资格检查（槽位检查）
	if rf.votedFor == -1 || rf.votedFor == args.CandidateId {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1 <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}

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
	// so follower can redirect clients
	LeaderId int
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
	} else if args.Term > rf.currentTerm {
		// 更新任期并确保自己转为 Follower
		rf.votedFor = -1
		rf.currentTerm = args.Term
	}
	// 日志一致性检查
	if args.PrevLogIndex >= len(rf.log) || (args.PrevLogIndex < len(rf.log) && rf.log[args.PrevLogIndex].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log) {
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
			idx := args.PrevLogIndex
			for rf.log[idx].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log)
		}
		return
	}
	// 解决冲突, 追加新日志
	DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
	DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex].Term, args.PreLogTerm)
	reply.Success = true
	rf.votedFor = args.LeaderId
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log) && rf.log[index+args.PrevLogIndex+1].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1] // 发现冲突，截断
		}
		if index+args.PrevLogIndex+1 >= len(rf.log) {
			rf.log = append(rf.log, entry)
		}
	}
	// 更新提交索引
	// If leaderCommit > commitIndex, set commitIndex = min(leaderCommit, index of last new entry)
	if args.LeaderCommit > rf.commitIndex {
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)-1)
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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
	isLeader = (rf.votedFor == rf.me)
	term = rf.currentTerm
	if isLeader == true {
		entry := LogEntry{
			Command: command,
			Term:    rf.currentTerm,
		}
		rf.log = append(rf.log, entry)
		// 同步更新自己的 matchIndex
		rf.matchIndex[rf.me] = len(rf.log) - 1
		index = len(rf.log) - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d", rf.currentTerm, rf.me, command, index)
	}
	// DPrintf("Start Follower %d Command %d", rf.me, command)
	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.
		rf.mu.Lock()
		// 没有接收到 heartbeat, 变成 Candidate
		if rf.votedFor == -1 {
			rf.votedFor = -2
		}
		// Candidate，开始选举
		if rf.votedFor == -2 {
			// term + 1 开启 election
			rf.currentTerm += 1
			// 统计获得票数
			count := 1
			DPrintf("Term %d server %d election", rf.currentTerm, rf.me)
			args := new(RequestVoteArgs)
			args.Term = rf.currentTerm
			args.CandidateId = rf.me
			args.LastLogIndex = len(rf.log) - 1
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
						if reply.VoteGranted == true {
							// 获得投票
							count++
							// DPrintf("%d", rf.votedFor)
							// 如果当前还是 Candidate, 且获得大多数投票，则成为领导者，启动 heartbeat
							if rf.votedFor == -2 && count > len(rf.peers)/2 {
								DPrintf("Term %d server %d Leader", rf.currentTerm, rf.me)
								rf.votedFor = rf.me
								for idx := range rf.peers {
									rf.nextIndex[idx] = len(rf.log)
									rf.matchIndex[idx] = 0
								}
								// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
								rf.matchIndex[rf.me] = len(rf.log) - 1
								go rf.heartbeat()
							}
						} else if rf.currentTerm < reply.Term {
							// 发现 Term 比自己更大的，转变为 Follower
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							// DPrintf("server %d become Follower", rf.me)
							rf.currentTerm = reply.Term
							rf.votedFor = -1
						}
					}
				}(idx)
			}
		}
		// 除了 Leader 之外其余 Follower 服务器变成未投票
		if rf.votedFor >= 0 && rf.votedFor != rf.me {
			rf.votedFor = -1
		}
		rf.mu.Unlock()
		// pause for a random amount of time between 50 and 350
		// milliseconds.
		// 暂停 600 到 900 ms, 等待超时
		ms := 600 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) heartbeat() {
	for true {
		rf.mu.Lock()
		// 不是领导者，退出
		if rf.votedFor != rf.me {
			rf.mu.Unlock()
			return
		}
		// DPrintf("hearbeat server %d", rf.me)
		// 检查法定人数（Check Quorum）

		// 创建协程并发处理 hearbeat，不等待返回
		for idx := range rf.peers {
			if idx == rf.me {
				continue
			}
			args := new(AppendEntriesArgs)
			args.Term = rf.currentTerm
			args.LeaderId = rf.me
			args.LeaderCommit = rf.commitIndex
			args.PrevLogIndex = rf.nextIndex[idx] - 1
			args.PreLogTerm = rf.log[args.PrevLogIndex].Term
			go func(target int) {
				reply := new(AppendEntriesReply)
				ok := rf.sendAppendEntries(target, args, reply)
				rf.mu.Lock()
				defer rf.mu.Unlock()
				if ok == true {
					// 发现 Term 比自己更大的，转变为 Follower
					if rf.currentTerm < reply.Term {
						// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
						rf.votedFor = -1
						rf.currentTerm = reply.Term
					} else if len(rf.log)-1 >= rf.nextIndex[target] || (reply.Success == false && rf.currentTerm == reply.Term) {
						// Follower 的 log 和自己不符合，发送 Leader 的 log
						// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
						args := new(AppendEntriesArgs)
						args.Term = rf.currentTerm
						args.LeaderId = rf.me
						args.PrevLogIndex = rf.nextIndex[target] - 1
						args.PreLogTerm = rf.log[args.PrevLogIndex].Term
						args.LeaderCommit = rf.commitIndex
						for idx := rf.nextIndex[target]; idx < len(rf.log); idx++ {
							args.Entries = append(args.Entries, rf.log[idx])
						}
						rf.mu.Unlock()
						reply := new(AppendEntriesReply)
						ok := rf.sendAppendEntries(target, args, reply)
						rf.mu.Lock()
						if ok == true {
							if rf.currentTerm < reply.Term {
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								rf.votedFor = -1
								rf.currentTerm = reply.Term
								return
							} else if reply.Success == false && rf.currentTerm >= reply.Term {
								if reply.ConflictingEntryTerm != -1 {
									if rf.log[reply.FirstIndex].Term == reply.ConflictingEntryTerm {
										rf.nextIndex[target] = reply.FirstIndex
									} else {
										idx := reply.FirstIndex
										for rf.log[idx].Term == rf.log[reply.FirstIndex].Term {
											idx--
										}
										rf.nextIndex[target] = idx + 1
									}
								} else {
									rf.nextIndex[target] = reply.FirstIndex
								}
							} else if reply.Success == true {
								DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
								// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
								// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
								rf.nextIndex[target] = args.PrevLogIndex + len(args.Entries) + 1
								rf.matchIndex[target] = args.PrevLogIndex + len(args.Entries)
								return
							}
						}
					}
				}
			}(idx)
		}
		rf.mu.Unlock()
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次
		// 暂停 300 ms, 等待超时
		ms := 300
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) server_task(applyCh chan raftapi.ApplyMsg) {
	for true {
		rf.mu.Lock()
		if rf.votedFor == rf.me {
			for i := len(rf.log) - 1; i > rf.commitIndex; i-- {
				count := 0
				for j := range rf.peers {
					if rf.matchIndex[j] >= i {
						count++
					}
				}
				if count > len(rf.peers)/2 && rf.log[i].Term == rf.currentTerm {
					rf.commitIndex = i
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
				}
			}
		}
		// All Servers:
		// If commitIndex > lastApplied: increment lastApplied, apply log[lastApplied] to state machine
		msgs := []raftapi.ApplyMsg{}
		for rf.commitIndex > rf.lastApplied {
			rf.lastApplied++
			var msg raftapi.ApplyMsg
			msg.CommandValid = true
			// 只放 Command
			msg.Command = rf.log[rf.lastApplied].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			applyCh <- msg
		}
		ms := 300
		time.Sleep(time.Duration(ms) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	// The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
	rf.log = append(rf.log, LogEntry{
		Term: 0,
	})
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log)
		rf.matchIndex[i] = 0
	}
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())

	// start ticker goroutine to start elections
	go rf.ticker()

	go rf.server_task(applyCh)

	return rf
}

```

```bash
$ make RUN="-run 3B" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3B
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  2.6s #peers 3 #RPCs    22 #Ops    3
--- PASS: TestBasicAgree3B (2.93s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  8.2s #peers 3 #RPCs    76 #Ops   11
--- PASS: TestRPCBytes3B (8.57s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  7.1s #peers 3 #RPCs    66 #Ops    3
--- PASS: TestFollowerFailure3B (7.39s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  7.5s #peers 3 #RPCs    92 #Ops    3
--- PASS: TestLeaderFailure3B (7.87s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time  9.7s #peers 3 #RPCs   115 #Ops    7
--- PASS: TestFailAgree3B (10.17s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  4.8s #peers 5 #RPCs   105 #Ops    2
--- PASS: TestFailNoAgree3B (5.37s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  1.7s #peers 3 #RPCs    12 #Ops    0
--- PASS: TestConcurrentStarts3B (2.09s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  9.8s #peers 3 #RPCs   103 #Ops    4
--- PASS: TestRejoin3B (10.16s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
^Cinfo: wrote visualization to /tmp/porcupine-303464128.html
exit status 1
FAIL    6.5840/raft1    57.734s
make: *** [Makefile:23: raft1] Interrupt

zxc@LAPTOP-STAR:~/6.5840/src$ make RUN="-run 3B" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3B
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  2.6s #peers 3 #RPCs    22 #Ops    3
--- PASS: TestBasicAgree3B (2.94s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
^Cinfo: wrote visualization to /tmp/porcupine-2859981481.html
exit status 1
FAIL    6.5840/raft1    10.470s
make: *** [Makefile:23: raft1] Interrupt

zxc@LAPTOP-STAR:~/6.5840/src$ make RUN="-run 3B" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3B
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  2.4s #peers 3 #RPCs    22 #Ops    3
--- PASS: TestBasicAgree3B (2.75s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  7.2s #peers 3 #RPCs    68 #Ops   11
--- PASS: TestRPCBytes3B (7.56s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  6.7s #peers 3 #RPCs    66 #Ops    3
--- PASS: TestFollowerFailure3B (7.05s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  7.2s #peers 3 #RPCs    90 #Ops    3
--- PASS: TestLeaderFailure3B (7.55s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time 10.3s #peers 3 #RPCs    93 #Ops    7
--- PASS: TestFailAgree3B (10.58s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  5.3s #peers 5 #RPCs   121 #Ops    2
--- PASS: TestFailNoAgree3B (5.94s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  1.7s #peers 3 #RPCs    12 #Ops    0
--- PASS: TestConcurrentStarts3B (1.99s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  7.8s #peers 3 #RPCs    92 #Ops    4
--- PASS: TestRejoin3B (8.17s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
  ... Passed --  time 69.0s #peers 5 #RPCs  2330 #Ops  102
--- PASS: TestBackup3B (69.54s)
=== RUN   TestCount3B
Test (3B): RPC counts aren't too high (reliable network)...
  ... Passed --  time  2.7s #peers 3 #RPCs    20 #Ops    0
--- PASS: TestCount3B (2.98s)
PASS
ok      6.5840/raft1    125.121s
zxc@LAPTOP-STAR:~/6.5840/src$ make RUN="-run 3B" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3B
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  2.5s #peers 3 #RPCs    22 #Ops    3
--- PASS: TestBasicAgree3B (2.84s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  7.4s #peers 3 #RPCs    70 #Ops   11
--- PASS: TestRPCBytes3B (7.76s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  6.4s #peers 3 #RPCs    60 #Ops    3
--- PASS: TestFollowerFailure3B (6.77s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  7.9s #peers 3 #RPCs    96 #Ops    3
--- PASS: TestLeaderFailure3B (8.25s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time  9.9s #peers 3 #RPCs    89 #Ops    7
--- PASS: TestFailAgree3B (10.27s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  4.8s #peers 5 #RPCs   100 #Ops    2
--- PASS: TestFailNoAgree3B (5.36s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  2.3s #peers 3 #RPCs    16 #Ops    0
--- PASS: TestConcurrentStarts3B (2.60s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  6.7s #peers 3 #RPCs    82 #Ops    4
--- PASS: TestRejoin3B (7.05s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
^Cinfo: wrote visualization to /tmp/porcupine-3085650951.html
exit status 1
FAIL    6.5840/raft1    63.503s
make: *** [Makefile:23: raft1] Interrupt

zxc@LAPTOP-STAR:~/6.5840/src$ make RUN="-run 3B" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3B
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  2.6s #peers 3 #RPCs    22 #Ops    3
--- PASS: TestBasicAgree3B (2.95s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  9.6s #peers 3 #RPCs    86 #Ops   11
--- PASS: TestRPCBytes3B (9.98s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  6.7s #peers 3 #RPCs    64 #Ops    3
--- PASS: TestFollowerFailure3B (7.16s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  8.1s #peers 3 #RPCs   100 #Ops    3
--- PASS: TestLeaderFailure3B (8.39s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time  9.8s #peers 3 #RPCs    87 #Ops    7
--- PASS: TestFailAgree3B (10.16s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  5.1s #peers 5 #RPCs   116 #Ops    2
--- PASS: TestFailNoAgree3B (5.69s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  1.7s #peers 3 #RPCs    12 #Ops    0
--- PASS: TestConcurrentStarts3B (2.06s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  9.5s #peers 3 #RPCs   101 #Ops    4
--- PASS: TestRejoin3B (9.85s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
info: wrote visualization to /tmp/porcupine-2612786379.html
    test.go:258: commit index=52 server=4 7930989410572347465 != server=2 2046463122681660793
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
info: wrote visualization to /tmp/porcupine-1925554937.html
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441 54:3764449296992208915]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441 54:3764449296992208915]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441 54:3764449296992208915]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441 54:3764449296992208915 55:2901151382936487750]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441 54:3764449296992208915 55:2901151382936487750]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441 54:3764449296992208915 55:2901151382936487750]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
info: wrote visualization to /tmp/porcupine-1218757827.html
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441 54:3764449296992208915 55:2901151382936487750 56:8830191715798244037]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441 54:3764449296992208915 55:2901151382936487750 56:8830191715798244037]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
2026/04/26 23:59:43 4: log map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:7930989410572347465 53:8752530688835228441 54:3764449296992208915 55:2901151382936487750 56:8830191715798244037]; server map[1:6143313804385370442 2:4364861415084186043 3:9178976847478150265 4:592869914083922313 5:6534746816063754744 6:1621279709702007221 7:2646078446088574449 8:6844779185772384229 9:1087295458507769608 10:4975114402694662010 11:989421084203875725 12:1357437930347401859 13:3229717280473306579 14:8377914089487791943 15:8001969594890223578 16:5975833019818723466 17:6084061844626221039 18:1457049386961096805 19:708456900360863942 20:1198631651020055384 21:4178986962834067772 22:9135623393538160432 23:7721545517884145637 24:5946133061251092426 25:8485448123098538882 26:7165091478419695357 27:7168086997190141609 28:3820523248938372291 29:5676999326790642435 30:5628711601305745832 31:3122420293293573036 32:6703329257574055991 33:2956079163286820962 34:8111606193275934648 35:8423872445653052615 36:8730271768047334540 37:3237649523149794218 38:4258024503387244701 39:5589828286846500733 40:7282114910151291558 41:1090104688353524998 42:3495820317150099186 43:4100297658267962172 44:8080388114138799562 45:1961805269886879529 46:612043998335442636 47:6440695888523751766 48:1354867553037047556 49:7984625223874753244 50:4761954447059358172 51:4788294121721976687 52:2046463122681660793 53:1649010352164586166 54:3470894203255170409 55:1482326341173530651 56:10915170980977202 57:7667145555133705790 58:5188025889357697944 59:8881287402087586359 60:1966893009730455328 61:6549546608412457673 62:378317316429691848 63:5115277817476102009 64:8930141604643160194 65:3215632084117925578 66:9215242016434118696 67:49168780096113903 68:8620059320687465409 69:4692195280666907362 70:3768779213460665731 71:592267433246875780 72:3644710171086340732 73:800323863107279978 74:3610425808369426770 75:6520310135277850129 76:2659431958271716647 77:6271509662070907865 78:466164246571553825 79:5326070321305898896 80:4304540497093518525 81:5289529139241921051 82:2591799050201709436 83:5986329578792712669 84:9049219489754636458 85:2073303545602134247 86:2482150991849651307 87:564289181158922 88:1067711352832262839 89:3668471064874310454 90:9051507469525152502 91:8391298058969887960 92:6683806557686564069 93:3358368461222895851 94:8938177711576125926 95:7584559104259345399 96:6263133549434797278 97:6260498746626705397 98:4945190233518184145 99:5428792545548824884 100:8751884509227733412 101:1532498898563746581]
--- FAIL: TestBackup3B (68.50s)
=== RUN   TestCount3B
Test (3B): RPC counts aren't too high (reliable network)...
  ... Passed --  time  3.1s #peers 3 #RPCs    22 #Ops    0
--- PASS: TestCount3B (3.39s)
FAIL
exit status 1
FAIL    6.5840/raft1    128.129s
make: *** [Makefile:23: raft1] Error 1
```

在 heartbeat 的 goroutine 内又同步发送了 `AppendEntries`，并且在发送前解锁，发送后重新加锁。由于 Go 协程调度，这可能导致 `rf.nextIndex[target]` 在发送过程中被别的 goroutine 改变，产生 越级 append 或 回退失效  

在等待回复的过程中，Leader 的 log 可能已经发生了变化（例如 Start() 被调用加入了新日志），或者 Leader 甚至已经因为任期更新变成了 Follower  

**RPC 乱序到达 (Out-of-Order)：** 并发地发送了一个纯心跳包（`Entries` 为空）和一个日志包。由于网络延迟，纯心跳包可能后到达 Follower。如果逻辑不严密，这个“迟到的空包”可能会让 Follower 误以为 Leader 没有新日志，甚至触发错误的截断逻辑  

**状态快照撕裂：** 如果在构建心跳参数和构建日志参数之间，释放了锁，此时 `rf.log` 或 `rf.nextIndex` 被其他操作修改了，发出去的两个包的 `PrevLogIndex` 会互相冲突，导致 Follower 的一致性检查频繁失败  

可能第一次 heartbeat时发送的包晚于第二次 hearbeat 时发送的包到达  

```markdown
Gemini：
这是一个非常核心且深入的问题。在 Raft 的实现中，**“分开发送”本身不是原罪，真正的错在于“并发地向同一个 Follower 发送多个未序列化的 AppendEntries 请求”**。

在 6.824/6.5840 的测试框架（`labrpc`）中，网络不仅会丢包，还会**极度夸张地乱序和延迟**。如果你把“心跳”和“数据同步”写成了两个各自独立运行的流程（比如一个由 Ticker 定期发，另一个由 `Start()` 触发独立发），就会产生极其破坏性的化学反应。

以下是分开发送导致测试失败的三个致命错误场景：

### 错误 1：网络乱序导致的一致性检查“误杀”

这是最常见的挂测试原因。Raft 极其依赖 `PrevLogIndex` 和 `PrevLogTerm` 来做日志一致性检查。

* **场景推演：**
    1. Leader 收到客户端新请求，追加到本地日志（Index=10）。
    2. **数据线程**向 Follower 发送数据包：`PrevLogIndex=9`, `Entries=[Log(10)]`。
    3. 仅仅过了 1 毫秒，**心跳线程**触发了，向同一个 Follower 发送心跳包：由于 Leader 认为数据已经发出去了，可能带着 `PrevLogIndex=10`, `Entries=[]`。
    4. **网络乱序发生！** 心跳包（后发）比数据包（先发）先到达 Follower。
* **灾难后果：**
    Follower 收到心跳包，一看 `PrevLogIndex=10`，但自己本地日志只有 9 呀！于是 **拒绝接收 (Success = false)** 并返回冲突。
    Leader 收到回包后，开始疯狂回退 `nextIndex`。等那个真正的数据包到达时，Leader 的内部状态已经一塌糊涂了，导致日志被重复发送甚至截断错误。

### 错误 2：回包处理的“交叉污染” (Race on Reply Processing)

当你分开发送时，Leader 会并发地等待同一个 Follower 的多个 RPC 回包。

* **场景推演：**
    1. 你发了一个旧的心跳包（RPC-A）。
    2. 你发了一个新的带数据的同步包（RPC-B）。
    3. 两个包都到达了 Follower，且 Follower 都处理成功了，返回两个 `Success = true`。
* **灾难后果：**
    RPC-B 先返回，Leader 开心地把 `matchIndex` 更新为 10，`nextIndex` 更新为 11。
    接着，**被网络延迟的 RPC-A（旧心跳）返回了**。由于你代码里的逻辑通常是：
    `rf.nextIndex[peer] = args.PrevLogIndex + len(args.Entries) + 1`
    RPC-A 当时的参数可能是 `PrevLogIndex=5` 且长度为 0。Leader 盲目处理这个旧回包，直接把刚刚涨到 11 的 `nextIndex` **一脚踢回到了 6**！
    结果就是：性能极差，无意义的重复发送，甚至触发测试框架的限制时间超时（Timeout）。

### 错误 3：并发读写导致“幽灵状态”快照

当你将两者分开写，通常意味着获取 `rf.log` 和更新参数的锁也是分开的。

* **灾难后果：**
    数据同步函数拿到了锁，读取了 `nextIndex=5`，准备复制 `rf.log[5:]`，然后释放了锁去发 RPC。
    就在释放锁的一瞬间，心跳函数拿到了锁，它也读到了 `nextIndex=5`，构造了一个空包发出去。
    这两个包携带了同样的 `PrevLogIndex`，但内容完全不同。Follower 的日志会在这两个包的交替到达中被反复截断、追加，极易引发 Index Out Of Bounds 的 Panic，或者无法选出新的 Leader。

---

### 总结：Raft 对通信的隐性要求

Raft 论文中虽然没有大声强调，但隐性要求了：**Leader 对单一个 Follower 的日志复制，最好是“串行化”的。** 换句话说，Leader 不应该在不知道上一个包究竟是死是活、到达没到达的情况下，又盲目地往同一个 Follower 丢包含不同上下游假设的新包（除非实现了非常严密的 Pipelining，但这在 Lab 3 纯属给自己找麻烦）。

**为什么你后来“合在一起”就过了？**
当你把心跳和数据追加合在同一个 `for` 循环中，由同一个定时器（或者统一的触发函数）在**同一把锁**的保护下进行判断时，你实际上做到了：
**每次向 Follower 发送的 RPC，都是当前 Leader 内部状态的一个绝对一致的、排他的快照。** 无论它是空包还是数据包，它都是当时那一刻唯一正确的真理。这就彻底消灭了上述三个问题。
```

合并 heartbeat 和 server_task为 serverTask，将 heartbeat 当选 Leader 时执行和 server_task server创建时循环 sleep 执行改为 serverTask server创建时循环 sleep 执行，并加入注释  

```go
package raft

// The file ../raftapi/raftapi.go defines the interface that raft must
// expose to servers (or the tester), but see comments below for each
// of these functions for more details.
//
// In addition,  Make() creates a new raft peer that implements the
// raft interface.

import (
	//	"bytes"

	"math/rand"
	"sync"
	"time"

	//	"6.5840/labgob"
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
	// -2表示Candidate, -1表示未投票的Follower, >0 && !=me 投票的Follower, ==me表示Leader
	// candidateId that received vote in current term (or null if none)
	votedFor int
	// log entries; each entry contains command for state machine, and term when entry was received by leader (first index is 1)
	log []LogEntry

	// index of highest log entry known to be committed (initialized to 0, increases monotonically)
	commitIndex int
	// index of highest log entry applied to state machine (initialized to 0, increases monotonically)
	lastApplied int

	// for each server, index of the next log entry to send to that server (initialized to leader last log index + 1)
	nextIndex []int
	// for each server, index of highest log entry known to be replicated on server (initialized to 0, increases monotonically)
	matchIndex []int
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
	isleader = (rf.votedFor == rf.me)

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
	DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	// 任期检查（门槛检查）
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
		return
	} else if args.Term > rf.currentTerm {
		// 遇到 Term 比自己大的，转变为 Follower
		rf.votedFor = -1
		rf.currentTerm = args.Term
	}
	// 投票资格检查（槽位检查）
	if rf.votedFor == -1 || rf.votedFor == args.CandidateId {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1 <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}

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
	// so follower can redirect clients
	LeaderId int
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
	} else if args.Term > rf.currentTerm {
		// 更新任期并确保自己转为 Follower
		rf.votedFor = -1
		rf.currentTerm = args.Term
	}
	// 日志一致性检查
	if args.PrevLogIndex >= len(rf.log) || (args.PrevLogIndex < len(rf.log) && rf.log[args.PrevLogIndex].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log) {
			// 回退一个 Term
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
			idx := args.PrevLogIndex
			for rf.log[idx].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			// 回退到当前 server log 末尾
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log)
		}
		return
	}
	// 解决冲突, 追加新日志
	if args.Entries != nil {
		DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
		DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex].Term, args.PreLogTerm)
	}
	reply.Success = true
	rf.votedFor = args.LeaderId
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	// 追加 log
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log) && rf.log[index+args.PrevLogIndex+1].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1] // 发现冲突，截断
		}
		if index+args.PrevLogIndex+1 >= len(rf.log) {
			rf.log = append(rf.log, entry)
		}
	}
	// 更新提交索引
	// If leaderCommit > commitIndex, set commitIndex = min(leaderCommit, index of last new entry)
	if args.LeaderCommit > rf.commitIndex {
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)-1)
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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
	isLeader = (rf.votedFor == rf.me)
	term = rf.currentTerm
	// 如果是 Leader, 将 command 加入 log, 在 serverTask 将 command 复制给其他 server
	if isLeader == true {
		entry := LogEntry{
			Command: command,
			Term:    rf.currentTerm,
		}
		rf.log = append(rf.log, entry)
		// 同步更新自己的 matchIndex
		rf.matchIndex[rf.me] = len(rf.log) - 1
		index = len(rf.log) - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d", rf.currentTerm, rf.me, command, index)
	}
	// DPrintf("Start Follower %d Command %d", rf.me, command)
	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.
		rf.mu.Lock()
		// 没有接收到 heartbeat 或者 replicateLog, 变成 Candidate
		if rf.votedFor == -1 {
			rf.votedFor = -2
		}
		// Candidate，开始选举
		if rf.votedFor == -2 {
			// term + 1 开启 election
			rf.currentTerm += 1
			// 统计获得票数
			count := 1
			DPrintf("Term %d server %d election", rf.currentTerm, rf.me)
			args := new(RequestVoteArgs)
			args.Term = rf.currentTerm
			args.CandidateId = rf.me
			args.LastLogIndex = len(rf.log) - 1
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
						if reply.VoteGranted == true {
							// 获得投票
							count++
							// DPrintf("%d", rf.votedFor)
							// 如果当前还是 Candidate, 且获得大多数投票，则成为领导者
							if rf.votedFor == -2 && count > len(rf.peers)/2 {
								DPrintf("Term %d server %d Leader", rf.currentTerm, rf.me)
								rf.votedFor = rf.me
								// 更新 nextIndex 和 matchIndex
								for idx := range rf.peers {
									rf.nextIndex[idx] = len(rf.log)
									rf.matchIndex[idx] = 0
								}
								// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
								rf.matchIndex[rf.me] = len(rf.log) - 1
							}
						} else if rf.currentTerm < reply.Term {
							// 发现 Term 比自己更大的，转变为 Follower
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							// DPrintf("server %d become Follower", rf.me)
							rf.currentTerm = reply.Term
							rf.votedFor = -1
						}
					}
				}(idx)
			}
		}
		// 除了 Leader 之外其余 Follower 服务器变成未投票
		if rf.votedFor >= 0 && rf.votedFor != rf.me {
			rf.votedFor = -1
		}
		rf.mu.Unlock()
		// pause for a random amount of time between 50 and 350
		// milliseconds.
		// 暂停 300 到 600 ms, 等待超时
		ms := 300 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) serverTask(applyCh chan raftapi.ApplyMsg) {
	for true {
		rf.mu.Lock()
		// 领导者
		// Leader Task
		if rf.votedFor == rf.me {
			// DPrintf("hearbeat server %d", rf.me)

			// 创建协程并发处理 Leader Task，不等待返回
			for idx := range rf.peers {
				if idx == rf.me {
					continue
				}
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderId = rf.me
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log); jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx])
					}
				}
				go func(target int) {
					reply := new(AppendEntriesReply)
					ok := rf.sendAppendEntries(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
					if ok == true {
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.votedFor = -1
							rf.currentTerm = reply.Term
							return
						} else if reply.Success == false && rf.currentTerm >= reply.Term {
							if reply.ConflictingEntryTerm != -1 {
								if rf.log[reply.FirstIndex].Term == reply.ConflictingEntryTerm {
									// 当前 log Term 和 Follower log Term 相同
									rf.nextIndex[target] = reply.FirstIndex
								} else {
									// 当前 log Term 和 Follower log Term 不同, 变成当前 log Term 第一项
									idx := reply.FirstIndex
									for rf.log[idx].Term == rf.log[reply.FirstIndex].Term {
										idx--
									}
									rf.nextIndex[target] = idx + 1
								}
							} else {
								// 回退到 Follower log 末尾
								rf.nextIndex[target] = reply.FirstIndex
							}
						} else if reply.Success == true {
							// replicate log 成功, 更新 nextIndex 和 matchIndex
							DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
							// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
							// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
							rf.nextIndex[target] = args.PrevLogIndex + len(args.Entries) + 1
							rf.matchIndex[target] = args.PrevLogIndex + len(args.Entries)
							return
						}
					}
				}(idx)
			}
			// If there exists an N such that N > commitIndex, a majority ofmatchIndex[i] ≥ N, and log[N].term == currentTerm: set commitIndex = N
			// 更新 commitIndex, 找到 replicate log 中的 Follower(matchIndex) 中的大多数
			// Leader 在计算法定人数（Quorum）时，只对自己 当前任期 的日志进行计数
			// Leader 只能提交自己 Term 内的 log, 从而被动提交 Term 内的 log
			for i := len(rf.log) - 1; i > rf.commitIndex; i-- {
				count := 0
				for j := range rf.peers {
					if rf.matchIndex[j] >= i {
						count++
					}
				}
				if count > len(rf.peers)/2 && rf.log[i].Term == rf.currentTerm {
					rf.commitIndex = i
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
				}
			}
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
			msg.Command = rf.log[rf.lastApplied].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			applyCh <- msg
		}
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次, 则 serverTask 150 执行一次
		// 暂停 150 ms, 等待超时
		ms := 150
		time.Sleep(time.Duration(ms) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	// The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
	rf.log = append(rf.log, LogEntry{
		Term: 0,
	})
	// 统一初始化所有 server nextIndex 和 matchIndex, 当选 Leader 时只需更新值
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log)
		rf.matchIndex[i] = 0
	}
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())

	// start ticker goroutine to start elections
	go rf.ticker()

	// 所有服务器开启 serverTask
	go rf.serverTask(applyCh)

	return rf
}

```

## Part 3C: persistence

### 通过测试代码(连续三十次测试都通过)

```go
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
	// rf.mu.Unlock()
	// DPrintf("server %d persist Encode", rf.me)
	raftstate := w.Bytes()
	rf.persister.Save(raftstate, nil)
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
	// d.Decode(&xxx) 会返回一个 error 对象
	if d.Decode(&currentTerm) != nil ||
		d.Decode(&votedFor) != nil ||
		d.Decode(&log) != nil {
		// 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
		DPrintf("server %d readPersist: decode error!", rf.me)
	} else {
		rf.mu.Lock()
		rf.currentTerm = currentTerm
		rf.votedFor = votedFor
		rf.log = log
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
	DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	// 任期检查（门槛检查）
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
		return
	} else if args.Term > rf.currentTerm {
		// 遇到 Term 比自己大的，转变为 Follower
		rf.votedFor = -1
		rf.persist()
		rf.currentTerm = args.Term
		rf.persist()
		rf.state = 2
	}
	// 投票资格检查（槽位检查）
	if rf.state == 2 && (rf.votedFor == -1 || rf.votedFor == args.CandidateId) {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1 <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			rf.persist()
			DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
			rf.lastHeartbeat = time.Now()
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}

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
	// so follower can redirect clients
	LeaderId int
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
	if args.PrevLogIndex >= len(rf.log) || (args.PrevLogIndex < len(rf.log) && rf.log[args.PrevLogIndex].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log) {
			// 回退一个 Term
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
			idx := args.PrevLogIndex
			// 必须增加 idx > 0 的判断，防止越界到 0 甚至 -1
			for idx > 0 && rf.log[idx].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			// 回退到当前 server log 末尾
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log)
		}
		// DPrintf("reply.ConflictingEntryTerm %d   reply.FirstIndex %d	len(rf.log) %d", reply.ConflictingEntryTerm, reply.FirstIndex, len(rf.log))
		return
	}
	// 解决冲突, 追加新日志
	if args.Entries != nil {
		DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
		DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex].Term, args.PreLogTerm)
	}
	reply.Success = true
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	// 追加 log
	modified := false
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log) && rf.log[index+args.PrevLogIndex+1].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1] // 发现冲突，截断
			modified = true
		}
		if index+args.PrevLogIndex+1 >= len(rf.log) {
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
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)-1)
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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
		rf.matchIndex[rf.me] = len(rf.log) - 1
		index = len(rf.log) - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d", rf.currentTerm, rf.me, command, index)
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
				args.LastLogIndex = len(rf.log) - 1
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
										rf.nextIndex[idx] = len(rf.log)
										rf.matchIndex[idx] = 0
									}
									// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
									rf.matchIndex[rf.me] = len(rf.log) - 1
								}
							} else if rf.currentTerm < reply.Term {
								// 发现 Term 比自己更大的，转变为 Follower
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								// DPrintf("server %d become Follower", rf.me)
								rf.currentTerm = reply.Term
								rf.persist()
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
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderId = rf.me
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log); jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx])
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
							rf.persist()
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
										rf.nextIndex[target] = idx + 1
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
							// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
							return
						}
					}
				}(idx)
			}
			// If there exists an N such that N > commitIndex, a majority ofmatchIndex[i] ≥ N, and log[N].term == currentTerm: set commitIndex = N
			// 更新 commitIndex, 找到 replicate log 中的 Follower(matchIndex) 中的大多数
			// Leader 在计算法定人数（Quorum）时，只对自己 当前任期 的日志进行计数
			// Leader 只能提交自己 Term 内的 log, 从而被动提交 Term 内的 log
			for i := len(rf.log) - 1; i > rf.commitIndex; i-- {
				count := 0
				for j := range rf.peers {
					if rf.matchIndex[j] >= i {
						count++
					}
				}
				if count > len(rf.peers)/2 && rf.log[i].Term == rf.currentTerm {
					rf.commitIndex = i
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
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

func (rf *Raft) serverTask(applyCh chan raftapi.ApplyMsg) {
	for true {
		rf.mu.Lock()
		// All Servers:
		// If commitIndex > lastApplied: increment lastApplied, apply log[lastApplied] to state machine
		// 所有服务器发现已经提交但是未应用 log 应用
		msgs := []raftapi.ApplyMsg{}
		for rf.commitIndex > rf.lastApplied {
			rf.lastApplied++
			var msg raftapi.ApplyMsg
			msg.CommandValid = true
			// 只放 Command
			msg.Command = rf.log[rf.lastApplied].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			applyCh <- msg
		}
		// 暂停 50~100 ms, 等待超时
		ms := 50 + (rand.Int63() % 50)
		time.Sleep(time.Duration(ms) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	rf.state = 2
	rf.lastHeartbeat = time.Now()
	// The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
	rf.log = append(rf.log, LogEntry{
		Term: 0,
	})

	// DPrintf("server %d readPersist", rf.me)
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())
	// DPrintf("server %d readPersist finihed", rf.me)

	// 根据恢复后的日志长度初始化 nextIndex
	// 统一初始化所有 server nextIndex 和 matchIndex, 当选 Leader 时只需更新值
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log)
		rf.matchIndex[i] = 0
	}

	// start ticker goroutine to start elections
	go rf.ticker()

	// 所有服务器开启 leaderTask 和 serverTask
	go rf.leaderTask()
	go rf.serverTask(applyCh)

	return rf
}

```

```bash
$ make RUN="-run 3C" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3C
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  6.2s #peers 3 #RPCs    76 #Ops    6
--- PASS: TestPersist13C (6.49s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 19.8s #peers 5 #RPCs   420 #Ops   16
--- PASS: TestPersist23C (20.34s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  3.0s #peers 3 #RPCs    42 #Ops    4
--- PASS: TestPersist33C (3.32s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
  ... Passed --  time 44.2s #peers 5 #RPCs   760 #Ops    2
--- PASS: TestFigure83C (44.74s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time 13.1s #peers 5 #RPCs   420 #Ops  246
--- PASS: TestUnreliableAgree3C (13.77s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
  ... Passed --  time 43.4s #peers 5 #RPCs  3352 #Ops    2
--- PASS: TestFigure8Unreliable3C (43.94s)
=== RUN   TestReliableChurn3C
Test (3C): churn (reliable network)...
  ... Passed --  time 17.1s #peers 5 #RPCs   624 #Ops    1
--- PASS: TestReliableChurn3C (17.69s)
=== RUN   TestUnreliableChurn3C
Test (3C): unreliable churn (unreliable network)...
  ... Passed --  time 17.3s #peers 5 #RPCs   468 #Ops    1
--- PASS: TestUnreliableChurn3C (17.81s)
PASS
ok      6.5840/raft1    169.147s
```

### 错误分析

使用原来的优化方法，即一次性为 nextIndex 后退多个条目，但是在 args.PreLogTerm = rf.log[args.PrevLogIndex].Term 处报错 panic: runtime error: index out of range [-1]  

导致 `nextIndex` 变成 0 并在 Leader 或 Follower 中引发越界崩溃的原因有两个  

1.`for` 循环递减时缺乏边界保护  
	在处理冲突时，使用了 `idx--` 来往前寻找同一个 Term 的第一条日志，但没有限制 `idx > 0`。如果 Term 恰好匹配，`idx` 会一路减到 `-1`，随后无论是 `rf.log[-1]` 还是 `idx + 1` 变成 `0` 赋值给 `nextIndex`，都会导致致命崩溃  

2.Leader 处理 RPC 响应时逻辑有误且越界  
	在 Leader 处理 `reply.Success == false` 时，有这样一段代码： `if rf.log[reply.FirstIndex].Term == reply.ConflictingEntryTerm` 这里非常危险！如果 Follower 返回的 `reply.FirstIndex` 超出了 Leader 当前的日志长度（`len(rf.log)`），直接访问就会导致 `index out of range`  

```go
package raft

// The file ../raftapi/raftapi.go defines the interface that raft must
// expose to servers (or the tester), but see comments below for each
// of these functions for more details.
//
// In addition,  Make() creates a new raft peer that implements the
// raft interface.

import (
    //  "bytes"

    "bytes"
    "math/rand"
    "sync"
    "time"

    //  "6.5840/labgob"
    "6.5840/labgob"
    "6.5840/labrpc"
    "6.5840/raftapi"
    tester "6.5840/tester1"
)

type LogEntry struct {
    Command interface{}
    Term    int
}

// A Go object implementing a single Raft peer.
type Raft struct {
    mu        sync.Mutex          // Lock to protect shared access to this peer's state
    peers     []*labrpc.ClientEnd // RPC end points of all peers
    persister *tester.Persister   // Object to hold this peer's persisted state
    me        int                 // this peer's index into peers[]

    // Your data here (3A, 3B, 3C).
    // Look at the paper's Figure 2 for a description of what
    // state a Raft server must maintain.
    // latest term server has seen (initialized to 0 on first boot, increases monotonically)
    currentTerm int
    // -2表示Candidate, -1表示未投票的Follower, >0 && !=me 投票的Follower, ==me表示Leader
    // candidateId that received vote in current term (or null if none)
    votedFor int
    // log entries; each entry contains command for state machine, and term when entry was received by leader (first index is 1)
    log []LogEntry

    // index of highest log entry known to be committed (initialized to 0, increases monotonically)
    commitIndex int
    // index of highest log entry applied to state machine (initialized to 0, increases monotonically)
    lastApplied int

    // for each server, index of the next log entry to send to that server (initialized to leader last log index + 1)
    nextIndex []int
    // for each server, index of highest log entry known to be replicated on server (initialized to 0, increases monotonically)
    matchIndex []int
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
    isleader = (rf.votedFor == rf.me)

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
    // rf.mu.Unlock()
    // DPrintf("server %d persist Encode", rf.me)
    raftstate := w.Bytes()
    rf.persister.Save(raftstate, nil)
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
    //    d.Decode(&yyy) != nil {
    //   error...
    // } else {
    //   rf.xxx = xxx
    //   rf.yyy = yyy
    // }
    r := bytes.NewBuffer(data)
    d := labgob.NewDecoder(r)
    var currentTerm int
    var votedFor int
    var log []LogEntry
    // d.Decode(&xxx) 会返回一个 error 对象
    if d.Decode(&currentTerm) != nil ||
        d.Decode(&votedFor) != nil ||
        d.Decode(&log) != nil {
        // 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
        DPrintf("server %d readPersist: decode error!", rf.me)
    } else {
        rf.mu.Lock()
        rf.currentTerm = currentTerm
        rf.votedFor = votedFor
        rf.log = log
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
        rf.persist()
        rf.currentTerm = args.Term
        rf.persist()
    }
    // 投票资格检查（槽位检查）
    if rf.votedFor == -1 || rf.votedFor == args.CandidateId {
        // 未投票，或者之前投过
        // 日志安全性检查（核心锁死逻辑）
        if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1 <= args.LastLogIndex) {
            // 日志不新于 Candidate, 则投票
            rf.votedFor = args.CandidateId
            // DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
            reply.VoteGranted = true
            rf.persist()
        } else {
            reply.VoteGranted = false
        }
    } else {
        // 已经投票，则不投票
        reply.VoteGranted = false
    }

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
// handler function on the server side does not return.  Thus there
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
    // so follower can redirect clients
    LeaderId int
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
    FirstIndex           int
}

func (rf *Raft) AppendEntries(args *AppendEntriesArgs, reply *AppendEntriesReply) {
    rf.mu.Lock()
    defer rf.mu.Unlock()
    // DPrintf("LeaderId %d   server %d term %d   args.Term %d", args.LeaderId, rf.me, rf.currentTerm, args.Term)
    // 任期（Term）检查
    if args.Term < rf.currentTerm {
        // Reply false if term < currentTerm
        // 当前服务器 Term 更大, 返回 Term
        reply.Success = false
        reply.Term = rf.currentTerm
        return
    } else if args.Term > rf.currentTerm {
        // 更新任期并确保自己转为 Follower
        rf.votedFor = -1
        rf.persist()
        rf.currentTerm = args.Term
        rf.persist()
    }
    // 日志一致性检查
    if args.PrevLogIndex >= len(rf.log) || (args.PrevLogIndex < len(rf.log) && rf.log[args.PrevLogIndex].Term != args.PreLogTerm) {
        // Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
        reply.Success = false
        reply.Term = rf.currentTerm
        // 快速回退优化
        // 当前 server Log 长度不大于 Leader Log
        if args.PrevLogIndex < len(rf.log) {
            // 回退一个 Term
            reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
            idx := args.PrevLogIndex
            for rf.log[idx].Term == reply.ConflictingEntryTerm {
                idx--
            }
            reply.FirstIndex = idx + 1
        } else {
            // 回退到当前 server log 末尾
            reply.ConflictingEntryTerm = -1
            reply.FirstIndex = len(rf.log)
        }
        DPrintf("reply.ConflictingEntryTerm %d   reply.FirstIndex %d    len(rf.log) %d", reply.ConflictingEntryTerm, reply.FirstIndex, len(rf.log))
        return
    }
    // 解决冲突, 追加新日志
    if args.Entries != nil {
        DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
        DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex].Term, args.PreLogTerm)
    }
    reply.Success = true
    rf.votedFor = args.LeaderId
    rf.persist()
    // If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
    // Append any new entries not already in the log
    // 追加 log
    for index, entry := range args.Entries {
        if index+args.PrevLogIndex+1 < len(rf.log) && rf.log[index+args.PrevLogIndex+1].Term != entry.Term {
            rf.log = rf.log[:index+args.PrevLogIndex+1] // 发现冲突，截断
            rf.persist()
        }
        if index+args.PrevLogIndex+1 >= len(rf.log) {
            rf.log = append(rf.log, entry)
            rf.persist()
        }
    }
    // 更新提交索引
    // If leaderCommit > commitIndex, set commitIndex = min(leaderCommit, index of last new entry)
    if args.LeaderCommit > rf.commitIndex {
        rf.commitIndex = min(args.LeaderCommit, len(rf.log)-1)
    }
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
    ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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
    isLeader = (rf.votedFor == rf.me)
    term = rf.currentTerm
    // 如果是 Leader, 将 command 加入 log, 在 serverTask 将 command 复制给其他 server
    if isLeader == true {
        entry := LogEntry{
            Command: command,
            Term:    rf.currentTerm,
        }
        rf.log = append(rf.log, entry)
        rf.persist()
        // 同步更新自己的 matchIndex
        rf.matchIndex[rf.me] = len(rf.log) - 1
        index = len(rf.log) - 1
        DPrintf("Term %d Start Leader %d Command %d idx %d", rf.currentTerm, rf.me, command, index)
    }
    // DPrintf("Start Follower %d Command %d", rf.me, command)
    return index, term, isLeader
}

func (rf *Raft) ticker() {
    for true {

        // Your code here (3A)
        // Check if a leader election should be started.
        rf.mu.Lock()
        // 没有接收到 heartbeat 或者 replicateLog, 变成 Candidate
        if rf.votedFor == -1 {
            rf.votedFor = -2
            rf.persist()
        }
        // Candidate，开始选举
        if rf.votedFor == -2 {
            // term + 1 开启 election
            rf.currentTerm += 1
            rf.persist()
            // 统计获得票数
            count := 1
            // DPrintf("Term %d server %d election", rf.currentTerm, rf.me)
            args := new(RequestVoteArgs)
            args.Term = rf.currentTerm
            args.CandidateId = rf.me
            args.LastLogIndex = len(rf.log) - 1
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
                        if reply.VoteGranted == true {
                            // 获得投票
                            count++
                            // DPrintf("%d", rf.votedFor)
                            // 如果当前还是 Candidate, 且获得大多数投票，则成为领导者
                            if rf.votedFor == -2 && count > len(rf.peers)/2 {
                                DPrintf("Term %d server %d Leader", rf.currentTerm, rf.me)
                                rf.votedFor = rf.me
                                rf.persist()
                                // 更新 nextIndex 和 matchIndex
                                for idx := range rf.peers {
                                    rf.nextIndex[idx] = len(rf.log)
                                    rf.matchIndex[idx] = 0
                                }
                                // 把 leader 自身的 matchIndex 设为 len(rf.log)-1
                                rf.matchIndex[rf.me] = len(rf.log) - 1
                            }
                        } else if rf.currentTerm < reply.Term {
                            // 发现 Term 比自己更大的，转变为 Follower
                            // If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
                            // DPrintf("server %d become Follower", rf.me)
                            rf.currentTerm = reply.Term
                            rf.persist()
                            rf.votedFor = -1
                            rf.persist()
                        }
                    }
                }(idx)
            }
        }
        // 除了 Leader 之外其余 Follower 服务器变成未投票
        if rf.votedFor >= 0 && rf.votedFor != rf.me {
            rf.votedFor = -1
            rf.persist()
        }
        rf.mu.Unlock()
        // pause for a random amount of time between 50 and 350
        // milliseconds.
        // 暂停 300 到 600 ms, 等待超时
        ms := 300 + (rand.Int63() % 300)
        time.Sleep(time.Duration(ms) * time.Millisecond)
    }
}

func (rf *Raft) serverTask(applyCh chan raftapi.ApplyMsg) {
    for true {
        rf.mu.Lock()
        // 领导者
        // Leader Task
        if rf.votedFor == rf.me {
            // DPrintf("hearbeat server %d", rf.me)

            // 创建协程并发处理 Leader Task，不等待返回
            for idx := range rf.peers {
                if idx == rf.me {
                    continue
                }
                args := new(AppendEntriesArgs)
                args.Term = rf.currentTerm
                args.LeaderId = rf.me
                args.LeaderCommit = rf.commitIndex
                args.PrevLogIndex = rf.nextIndex[idx] - 1
                args.PreLogTerm = rf.log[args.PrevLogIndex].Term
                // 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
                if len(rf.log)-1 >= rf.nextIndex[idx] {
                    // Follower 的 log 和自己不符合，发送 Leader 的 log
                    for jdx := rf.nextIndex[idx]; jdx < len(rf.log); jdx++ {
                        args.Entries = append(args.Entries, rf.log[jdx])
                    }
                }
                go func(target int) {
                    reply := new(AppendEntriesReply)
                    ok := rf.sendAppendEntries(target, args, reply)
                    rf.mu.Lock()
                    defer rf.mu.Unlock()
                    // 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
                    if ok == true {
                        // 发现 Term 比自己更大的，转变为 Follower
                        if rf.currentTerm < reply.Term {
                            // If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
                            rf.votedFor = -1
                            rf.persist()
                            rf.currentTerm = reply.Term
                            rf.persist()
                            return
                        } else if reply.Success == false && rf.currentTerm >= reply.Term {
                            // nextIndex
                            if reply.ConflictingEntryTerm != -1 {
                                if rf.log[reply.FirstIndex].Term == reply.ConflictingEntryTerm {
                                    // 当前 log Term 和 Follower log Term 相同
                                    rf.nextIndex[target] = reply.FirstIndex
                                } else {
                                    // 当前 log Term 和 Follower log Term 不同, 变成当前 log Term 第一项
                                    idx := reply.FirstIndex
                                    for rf.log[idx].Term == rf.log[reply.FirstIndex].Term {
                                        idx--
                                    }
                                    rf.nextIndex[target] = idx + 1
                                }
                            } else {
                                // 回退到 Follower log 末尾
                                rf.nextIndex[target] = reply.FirstIndex
                            }
                            
                            // log.Printf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
                            DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
                        } else if reply.Success == true {
                            // replicate log 成功, 更新 nextIndex 和 matchIndex
                            // DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
                            // 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
                            // 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
                            rf.nextIndex[target] = args.PrevLogIndex + len(args.Entries) + 1
                            rf.matchIndex[target] = args.PrevLogIndex + len(args.Entries)
                            DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
                            return
                        }
                    }
                }(idx)
            }
            // If there exists an N such that N > commitIndex, a majority ofmatchIndex[i] ≥ N, and log[N].term == currentTerm: set commitIndex = N
            // 更新 commitIndex, 找到 replicate log 中的 Follower(matchIndex) 中的大多数
            // Leader 在计算法定人数（Quorum）时，只对自己 当前任期 的日志进行计数
            // Leader 只能提交自己 Term 内的 log, 从而被动提交 Term 内的 log
            for i := len(rf.log) - 1; i > rf.commitIndex; i-- {
                count := 0
                for j := range rf.peers {
                    if rf.matchIndex[j] >= i {
                        count++
                    }
                }
                if count > len(rf.peers)/2 && rf.log[i].Term == rf.currentTerm {
                    rf.commitIndex = i
                    DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
                    break
                }
            }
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
            msg.Command = rf.log[rf.lastApplied].Command
            msg.CommandIndex = rf.lastApplied
            msgs = append(msgs, msg)
            DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied].Term)
        }
        rf.mu.Unlock()
        // 不要在持锁时向管道发送数据
        // 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
        for _, msg := range msgs {
            applyCh <- msg
        }
        // 领导者每秒发送心跳 RPC 的次数不得超过 10 次, 则 serverTask 150 执行一次
        // 暂停 150 ms, 等待超时
        ms := 150
        time.Sleep(time.Duration(ms) * time.Millisecond)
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
    rf.commitIndex = 0
    rf.lastApplied = 0
    // 最开始为 未投票的 Follower
    rf.votedFor = -1
    // The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
    rf.log = append(rf.log, LogEntry{
        Term: 0,
    })
    // 统一初始化所有 server nextIndex 和 matchIndex, 当选 Leader 时只需更新值
    rf.nextIndex = make([]int, len(rf.peers))
    rf.matchIndex = make([]int, len(rf.peers))
    for i := range rf.peers {
        rf.nextIndex[i] = len(rf.log)
        rf.matchIndex[i] = 0
    }
    // DPrintf("server %d readPersist", rf.me)
    // initialize from state persisted before a crash
    rf.readPersist(persister.ReadRaftState())
    // DPrintf("server %d readPersist finihed", rf.me)

    // start ticker goroutine to start elections
    go rf.ticker()

    // 所有服务器开启 serverTask
    go rf.serverTask(applyCh)

    return rf
}

```

```bash
$ make RUN="-run 3C" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3C
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  8.7s #peers 3 #RPCs   110 #Ops    6
--- PASS: TestPersist13C (9.00s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 24.4s #peers 5 #RPCs   532 #Ops   16
--- PASS: TestPersist23C (24.93s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  5.1s #peers 3 #RPCs    68 #Ops    4
--- PASS: TestPersist33C (5.43s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
  ... Passed --  time 59.6s #peers 5 #RPCs  1354 #Ops    2
--- PASS: TestFigure83C (60.20s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time 16.1s #peers 5 #RPCs   433 #Ops  246
--- PASS: TestUnreliableAgree3C (16.69s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
panic: runtime error: index out of range [-1]

goroutine 14 [running]:
6.5840/raft1.(*Raft).serverTask(0xc00012ebe0, 0xc000100380)
        /home/zxc/6.5840/src/raft1/raft.go:489 +0x1079
created by 6.5840/raft1.Make in goroutine 1
        /home/zxc/6.5840/src/raft1/raft.go:646 +0x608
panic: runtime error: index out of range [-1]

goroutine 52 [running]:
6.5840/raft1.(*Raft).serverTaskFatal: (0xc0001a2000, 0xc0001a0000)
        /home/zxc/6.5840/src/raft1/raft.goone(396) failed to reach agreement:489 +0x1079

created by 6.5840/raft1.Make in goroutine 1        /home/zxc/6.5840/src/raft1/test.go:353

        /home/zxc/6.5840/src/raft1/raft.go:646 +0x608
        /home/zxc/6.5840/src/raft1/raft_test.go:1026
2026/04/28 00:47:28 checkpointPersister: no return
exit status 1
FAIL    6.5840/raft1    169.009s
make: *** [Makefile:23: raft1] Error 1
```

在 AppendEntries 中快速优化部分加入 idx>0 的判断，防止越界  

```go
// 快速回退优化
// 当前 server Log 长度不大于 Leader Log
if args.PrevLogIndex < len(rf.log) {
    // 回退一个 Term
    reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
    idx := args.PrevLogIndex
    // 必须增加 idx > 0 的判断，防止越界到 0 甚至 -1
    for idx > 0 && rf.log[idx].Term == reply.ConflictingEntryTerm {
        idx--
    }
    reply.FirstIndex = idx + 1
} else {
    // 回退到当前 server log 末尾
    reply.ConflictingEntryTerm = -1
    reply.FirstIndex = len(rf.log)
}
```

在 serverTask 中加入兜底机制，保证 nextIndex 永远 >= 1  

```go
// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
if rf.nextIndex[target] < 1 {
    rf.nextIndex[target] = 1
}
```

修改后完整代码，不再报错越界，但是测试 Test (3C): Figure 8 (unreliable) (unreliable network)...，报错 Fatal: one(2835) failed to reach agreement  

```go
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
	// -2表示Candidate, -1表示未投票的Follower, >0 && !=me 投票的Follower, ==me表示Leader
	// candidateId that received vote in current term (or null if none)
	votedFor int
	// log entries; each entry contains command for state machine, and term when entry was received by leader (first index is 1)
	log []LogEntry

	// index of highest log entry known to be committed (initialized to 0, increases monotonically)
	commitIndex int
	// index of highest log entry applied to state machine (initialized to 0, increases monotonically)
	lastApplied int

	// for each server, index of the next log entry to send to that server (initialized to leader last log index + 1)
	nextIndex []int
	// for each server, index of highest log entry known to be replicated on server (initialized to 0, increases monotonically)
	matchIndex []int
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
	isleader = (rf.votedFor == rf.me)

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
	// rf.mu.Unlock()
	// DPrintf("server %d persist Encode", rf.me)
	raftstate := w.Bytes()
	rf.persister.Save(raftstate, nil)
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
	// d.Decode(&xxx) 会返回一个 error 对象
	if d.Decode(&currentTerm) != nil ||
		d.Decode(&votedFor) != nil ||
		d.Decode(&log) != nil {
		// 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
		DPrintf("server %d readPersist: decode error!", rf.me)
	} else {
		rf.mu.Lock()
		rf.currentTerm = currentTerm
		rf.votedFor = votedFor
		rf.log = log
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
		rf.persist()
		rf.currentTerm = args.Term
		rf.persist()
	}
	// 投票资格检查（槽位检查）
	if rf.votedFor == -1 || rf.votedFor == args.CandidateId {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1 <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			// DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
			rf.persist()
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}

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
	// so follower can redirect clients
	LeaderId int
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
	} else if args.Term > rf.currentTerm {
		// 更新任期并确保自己转为 Follower
		rf.votedFor = -1
		rf.persist()
		rf.currentTerm = args.Term
		rf.persist()
	}
	// 日志一致性检查
	if args.PrevLogIndex >= len(rf.log) || (args.PrevLogIndex < len(rf.log) && rf.log[args.PrevLogIndex].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log) {
			// 回退一个 Term
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
			idx := args.PrevLogIndex
			// 必须增加 idx > 0 的判断，防止越界到 0 甚至 -1
			for idx > 0 && rf.log[idx].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			// 回退到当前 server log 末尾
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log)
		}
		DPrintf("reply.ConflictingEntryTerm %d   reply.FirstIndex %d	len(rf.log) %d", reply.ConflictingEntryTerm, reply.FirstIndex, len(rf.log))
		return
	}
	// 解决冲突, 追加新日志
	if args.Entries != nil {
		DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
		DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex].Term, args.PreLogTerm)
	}
	reply.Success = true
	rf.votedFor = args.LeaderId
	rf.persist()
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	// 追加 log
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log) && rf.log[index+args.PrevLogIndex+1].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1] // 发现冲突，截断
			rf.persist()
		}
		if index+args.PrevLogIndex+1 >= len(rf.log) {
			rf.log = append(rf.log, entry)
			rf.persist()
		}
	}
	// 更新提交索引
	// If leaderCommit > commitIndex, set commitIndex = min(leaderCommit, index of last new entry)
	if args.LeaderCommit > rf.commitIndex {
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)-1)
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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
	isLeader = (rf.votedFor == rf.me)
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
		rf.matchIndex[rf.me] = len(rf.log) - 1
		index = len(rf.log) - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d", rf.currentTerm, rf.me, command, index)
	}
	// DPrintf("Start Follower %d Command %d", rf.me, command)
	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.
		rf.mu.Lock()
		// 没有接收到 heartbeat 或者 replicateLog, 变成 Candidate
		if rf.votedFor == -1 {
			rf.votedFor = -2
			rf.persist()
		}
		// Candidate，开始选举
		if rf.votedFor == -2 {
			// term + 1 开启 election
			rf.currentTerm += 1
			rf.persist()
			// 统计获得票数
			count := 1
			// DPrintf("Term %d server %d election", rf.currentTerm, rf.me)
			args := new(RequestVoteArgs)
			args.Term = rf.currentTerm
			args.CandidateId = rf.me
			args.LastLogIndex = len(rf.log) - 1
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
						if reply.VoteGranted == true {
							// 获得投票
							count++
							// DPrintf("%d", rf.votedFor)
							// 如果当前还是 Candidate, 且获得大多数投票，则成为领导者
							if rf.votedFor == -2 && count > len(rf.peers)/2 {
								DPrintf("Term %d server %d Leader", rf.currentTerm, rf.me)
								rf.votedFor = rf.me
								rf.persist()
								// 更新 nextIndex 和 matchIndex
								for idx := range rf.peers {
									rf.nextIndex[idx] = len(rf.log)
									rf.matchIndex[idx] = 0
								}
								// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
								rf.matchIndex[rf.me] = len(rf.log) - 1
							}
						} else if rf.currentTerm < reply.Term {
							// 发现 Term 比自己更大的，转变为 Follower
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							// DPrintf("server %d become Follower", rf.me)
							rf.currentTerm = reply.Term
							rf.persist()
							rf.votedFor = -1
							rf.persist()
						}
					}
				}(idx)
			}
		}
		// 除了 Leader 之外其余 Follower 服务器变成未投票
		if rf.votedFor >= 0 && rf.votedFor != rf.me {
			rf.votedFor = -1
			rf.persist()
		}
		rf.mu.Unlock()
		// pause for a random amount of time between 50 and 350
		// milliseconds.
		// 暂停 300 到 600 ms, 等待超时
		ms := 300 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) serverTask(applyCh chan raftapi.ApplyMsg) {
	for true {
		rf.mu.Lock()
		// 领导者
		// Leader Task
		if rf.votedFor == rf.me {
			// DPrintf("hearbeat server %d", rf.me)

			// 创建协程并发处理 Leader Task，不等待返回
			for idx := range rf.peers {
				if idx == rf.me {
					continue
				}
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderId = rf.me
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log); jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx])
					}
				}
				go func(target int) {
					reply := new(AppendEntriesReply)
					ok := rf.sendAppendEntries(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
					if ok == true {
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.votedFor = -1
							rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else if reply.Success == false && rf.currentTerm >= reply.Term {
							if reply.ConflictingEntryTerm != -1 {
								if rf.log[reply.FirstIndex].Term == reply.ConflictingEntryTerm {
									// 当前 log Term 和 Follower log Term 相同
									rf.nextIndex[target] = reply.FirstIndex
								} else {
									// 当前 log Term 和 Follower log Term 不同, 变成当前 log Term 第一项
									idx := reply.FirstIndex
									for rf.log[idx].Term == rf.log[reply.FirstIndex].Term {
										idx--
									}
									rf.nextIndex[target] = idx + 1
								}
							} else {
								// 回退到 Follower log 末尾
								rf.nextIndex[target] = reply.FirstIndex
							}
							// if reply.ConflictingEntryTerm == -1 {
							// 	rf.nextIndex[target] = reply.FirstIndex
							// } else {
							// 	flag := false
							// 	for idx := len(rf.log) - 1; idx >= 0; idx-- {
							// 		if rf.log[idx].Term == reply.ConflictingEntryTerm {
							// 			rf.nextIndex[target] = idx + 1
							// 			flag = true
							// 			break
							// 		}
							// 	}
							// 	if flag == false {
							// 		rf.nextIndex[target] = reply.FirstIndex
							// 	}
							// }
							// 【强制兜底】由于 index 0 是 Dummy Entry，强力保证 nextIndex 永远 >= 1
							if rf.nextIndex[target] < 1 {
								rf.nextIndex[target] = 1
							}
							// log.Printf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
							DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
						} else if reply.Success == true {
							// replicate log 成功, 更新 nextIndex 和 matchIndex
							// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
							// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
							// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
							rf.nextIndex[target] = args.PrevLogIndex + len(args.Entries) + 1
							rf.matchIndex[target] = args.PrevLogIndex + len(args.Entries)
							DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
							return
						}
					}
				}(idx)
			}
			// If there exists an N such that N > commitIndex, a majority ofmatchIndex[i] ≥ N, and log[N].term == currentTerm: set commitIndex = N
			// 更新 commitIndex, 找到 replicate log 中的 Follower(matchIndex) 中的大多数
			// Leader 在计算法定人数（Quorum）时，只对自己 当前任期 的日志进行计数
			// Leader 只能提交自己 Term 内的 log, 从而被动提交 Term 内的 log
			for i := len(rf.log) - 1; i > rf.commitIndex; i-- {
				count := 0
				for j := range rf.peers {
					if rf.matchIndex[j] >= i {
						count++
					}
				}
				if count > len(rf.peers)/2 && rf.log[i].Term == rf.currentTerm {
					rf.commitIndex = i
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
				}
			}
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
			msg.Command = rf.log[rf.lastApplied].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			applyCh <- msg
		}
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次, 则 serverTask 150 执行一次
		// 暂停 150 ms, 等待超时
		ms := 150
		time.Sleep(time.Duration(ms) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	// The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
	rf.log = append(rf.log, LogEntry{
		Term: 0,
	})
	// 统一初始化所有 server nextIndex 和 matchIndex, 当选 Leader 时只需更新值
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log)
		rf.matchIndex[i] = 0
	}
	// DPrintf("server %d readPersist", rf.me)
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())
	// DPrintf("server %d readPersist finihed", rf.me)

	// start ticker goroutine to start elections
	go rf.ticker()

	// 所有服务器开启 serverTask
	go rf.serverTask(applyCh)

	return rf
}

```

```bash
$ make RUN="-run 3C" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3C
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  6.2s #peers 3 #RPCs    78 #Ops    6
--- PASS: TestPersist13C (6.54s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 26.3s #peers 5 #RPCs   568 #Ops   16
--- PASS: TestPersist23C (26.85s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  5.2s #peers 3 #RPCs    66 #Ops    4
--- PASS: TestPersist33C (5.49s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
  ... Passed --  time 49.4s #peers 5 #RPCs  1145 #Ops    2
--- PASS: TestFigure83C (49.97s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time 16.1s #peers 5 #RPCs   420 #Ops  246
--- PASS: TestUnreliableAgree3C (16.68s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
Fatal: one(1455) failed to reach agreement
        /home/zxc/6.5840/src/raft1/test.go:353
        /home/zxc/6.5840/src/raft1/raft_test.go:1026
info: wrote visualization to /tmp/porcupine-2088247877.html
--- FAIL: TestFigure8Unreliable3C (51.66s)
=== RUN   TestReliableChurn3C
Test (3C): churn (reliable network)...
  ... Passed --  time 17.2s #peers 5 #RPCs   592 #Ops    1
--- PASS: TestReliableChurn3C (17.74s)
=== RUN   TestUnreliableChurn3C
Test (3C): unreliable churn (unreliable network)...
  ... Passed --  time 17.1s #peers 5 #RPCs   496 #Ops    1
--- PASS: TestUnreliableChurn3C (17.62s)
FAIL
exit status 1
FAIL    6.5840/raft1    192.578s
make: *** [Makefile:23: raft1] Error 1
```

改用实验部分推荐优化机制，报错超时 checking agreement of 5326 by at least 5 servers with retry: failed after 10-second timeout  

**为什么用 `votedFor` 模拟定时器会引发超时？**  
	在 Raft 协议中，`votedFor` 是被严格保护的持久化状态，它的唯一含义是：“在当前的 Term 内，我已经把唯二的选票投给了谁”。 如果为了模拟定时器，在 `ticker` 里把它强行置为 `-1`，这意味着服务器在一个任期内可以无限次投票。这会引发“脑裂”（同一个 Term 选出多个 Leader），多个 Leader 疯狂互相覆盖对方的日志，导致 `commitIndex` 永远无法推进到大多数节点，最终 10 秒超时  

```go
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
	// -2表示Candidate, -1表示未投票的Follower, >0 && !=me 投票的Follower, ==me表示Leader
	// candidateId that received vote in current term (or null if none)
	votedFor int
	// log entries; each entry contains command for state machine, and term when entry was received by leader (first index is 1)
	log []LogEntry

	// index of highest log entry known to be committed (initialized to 0, increases monotonically)
	commitIndex int
	// index of highest log entry applied to state machine (initialized to 0, increases monotonically)
	lastApplied int

	// for each server, index of the next log entry to send to that server (initialized to leader last log index + 1)
	nextIndex []int
	// for each server, index of highest log entry known to be replicated on server (initialized to 0, increases monotonically)
	matchIndex []int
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
	isleader = (rf.votedFor == rf.me)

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
	// rf.mu.Unlock()
	// DPrintf("server %d persist Encode", rf.me)
	raftstate := w.Bytes()
	rf.persister.Save(raftstate, nil)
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
	// d.Decode(&xxx) 会返回一个 error 对象
	if d.Decode(&currentTerm) != nil ||
		d.Decode(&votedFor) != nil ||
		d.Decode(&log) != nil {
		// 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
		DPrintf("server %d readPersist: decode error!", rf.me)
	} else {
		rf.mu.Lock()
		rf.currentTerm = currentTerm
		rf.votedFor = votedFor
		rf.log = log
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
		rf.persist()
		rf.currentTerm = args.Term
		rf.persist()
	}
	// 投票资格检查（槽位检查）
	if rf.votedFor == -1 || rf.votedFor == args.CandidateId {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1 <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			// DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
			rf.persist()
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}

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
	// so follower can redirect clients
	LeaderId int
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
	} else if args.Term > rf.currentTerm {
		// 更新任期并确保自己转为 Follower
		rf.votedFor = -1
		rf.persist()
		rf.currentTerm = args.Term
		rf.persist()
	}
	// 日志一致性检查
	if args.PrevLogIndex >= len(rf.log) || (args.PrevLogIndex < len(rf.log) && rf.log[args.PrevLogIndex].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log) {
			// 回退一个 Term
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
			idx := args.PrevLogIndex
			// 必须增加 idx > 0 的判断，防止越界到 0 甚至 -1
			for idx > 0 && rf.log[idx].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			// 回退到当前 server log 末尾
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log)
		}
		DPrintf("reply.ConflictingEntryTerm %d   reply.FirstIndex %d	len(rf.log) %d", reply.ConflictingEntryTerm, reply.FirstIndex, len(rf.log))
		return
	}
	// 解决冲突, 追加新日志
	if args.Entries != nil {
		DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
		DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex].Term, args.PreLogTerm)
	}
	reply.Success = true
	rf.votedFor = args.LeaderId
	rf.persist()
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	// 追加 log
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log) && rf.log[index+args.PrevLogIndex+1].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1] // 发现冲突，截断
			rf.persist()
		}
		if index+args.PrevLogIndex+1 >= len(rf.log) {
			rf.log = append(rf.log, entry)
			rf.persist()
		}
	}
	// 更新提交索引
	// If leaderCommit > commitIndex, set commitIndex = min(leaderCommit, index of last new entry)
	if args.LeaderCommit > rf.commitIndex {
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)-1)
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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
	isLeader = (rf.votedFor == rf.me)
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
		rf.matchIndex[rf.me] = len(rf.log) - 1
		index = len(rf.log) - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d", rf.currentTerm, rf.me, command, index)
	}
	// DPrintf("Start Follower %d Command %d", rf.me, command)
	return index, term, isLeader
}

func (rf *Raft) ticker() {
	for true {

		// Your code here (3A)
		// Check if a leader election should be started.
		rf.mu.Lock()
		// 没有接收到 heartbeat 或者 replicateLog, 变成 Candidate
		if rf.votedFor == -1 {
			rf.votedFor = -2
			rf.persist()
		}
		// Candidate，开始选举
		if rf.votedFor == -2 {
			// term + 1 开启 election
			rf.currentTerm += 1
			rf.persist()
			// 统计获得票数
			count := 1
			// DPrintf("Term %d server %d election", rf.currentTerm, rf.me)
			args := new(RequestVoteArgs)
			args.Term = rf.currentTerm
			args.CandidateId = rf.me
			args.LastLogIndex = len(rf.log) - 1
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
						if reply.VoteGranted == true {
							// 获得投票
							count++
							// DPrintf("%d", rf.votedFor)
							// 如果当前还是 Candidate, 且获得大多数投票，则成为领导者
							if rf.votedFor == -2 && count > len(rf.peers)/2 {
								DPrintf("Term %d server %d Leader", rf.currentTerm, rf.me)
								rf.votedFor = rf.me
								rf.persist()
								// 更新 nextIndex 和 matchIndex
								for idx := range rf.peers {
									rf.nextIndex[idx] = len(rf.log)
									rf.matchIndex[idx] = 0
								}
								// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
								rf.matchIndex[rf.me] = len(rf.log) - 1
							}
						} else if rf.currentTerm < reply.Term {
							// 发现 Term 比自己更大的，转变为 Follower
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							// DPrintf("server %d become Follower", rf.me)
							rf.currentTerm = reply.Term
							rf.persist()
							rf.votedFor = -1
							rf.persist()
						}
					}
				}(idx)
			}
		}
		// 除了 Leader 之外其余 Follower 服务器变成未投票
		if rf.votedFor >= 0 && rf.votedFor != rf.me {
			rf.votedFor = -1
			rf.persist()
		}
		rf.mu.Unlock()
		// pause for a random amount of time between 50 and 350
		// milliseconds.
		// 暂停 300 到 600 ms, 等待超时
		ms := 300 + (rand.Int63() % 300)
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
}

func (rf *Raft) serverTask(applyCh chan raftapi.ApplyMsg) {
	for true {
		rf.mu.Lock()
		// 领导者
		// Leader Task
		if rf.votedFor == rf.me {
			// DPrintf("hearbeat server %d", rf.me)

			// 创建协程并发处理 Leader Task，不等待返回
			for idx := range rf.peers {
				if idx == rf.me {
					continue
				}
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderId = rf.me
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log); jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx])
					}
				}
				go func(target int) {
					reply := new(AppendEntriesReply)
					ok := rf.sendAppendEntries(target, args, reply)
					rf.mu.Lock()
					defer rf.mu.Unlock()
					// 不要在 heartbeat 的 RPC 响应处理里写死循环重试。下一次 heartbeat 循环会自动根据更新后的 nextIndex 带上正确的日志去重试
					if ok == true {
						// 发现 Term 比自己更大的，转变为 Follower
						if rf.currentTerm < reply.Term {
							// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
							rf.votedFor = -1
							rf.persist()
							rf.currentTerm = reply.Term
							rf.persist()
							return
						} else if reply.Success == false && rf.currentTerm >= reply.Term {
							// if reply.ConflictingEntryTerm != -1 {
							// 	if rf.log[reply.FirstIndex].Term == reply.ConflictingEntryTerm {
							// 		// 当前 log Term 和 Follower log Term 相同
							// 		rf.nextIndex[target] = reply.FirstIndex
							// 	} else {
							// 		// 当前 log Term 和 Follower log Term 不同, 变成当前 log Term 第一项
							// 		idx := reply.FirstIndex
							// 		for rf.log[idx].Term == rf.log[reply.FirstIndex].Term {
							// 			idx--
							// 		}
							// 		rf.nextIndex[target] = idx + 1
							// 	}
							// } else {
							// 	// 回退到 Follower log 末尾
							// 	rf.nextIndex[target] = reply.FirstIndex
							// }
							if reply.ConflictingEntryTerm == -1 {
								rf.nextIndex[target] = reply.FirstIndex
							} else {
								flag := false
								for idx := len(rf.log) - 1; idx >= 0; idx-- {
									if rf.log[idx].Term == reply.ConflictingEntryTerm {
										rf.nextIndex[target] = idx + 1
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
							DPrintf("%v Leader %d server %d args.PrevLogIndex %d args.PreLogTerm %d nextIndex %d reply.FirstIndex %d reply.ConflictingEntryTerm %d", reply.Success, rf.me, target, args.PrevLogIndex, args.PreLogTerm, rf.nextIndex[target], reply.FirstIndex, reply.ConflictingEntryTerm)
						} else if reply.Success == true {
							// replicate log 成功, 更新 nextIndex 和 matchIndex
							// DPrintf("Term %d Append Entries to server %d", rf.currentTerm, target)
							// 由于 RPC 是异步的，当收到 Success 时，rf.log 可能已经长大了。直接用当前的 len(rf.log) 去更新，会导致 matchIndex 虚高（越级跳过了还没确认的日志）
							// 必须根据发送 RPC 时那个包里的 PrevLogIndex + len(Entries) 来更新
							rf.nextIndex[target] = args.PrevLogIndex + len(args.Entries) + 1
							rf.matchIndex[target] = args.PrevLogIndex + len(args.Entries)
							DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
							return
						}
					}
				}(idx)
			}
			// If there exists an N such that N > commitIndex, a majority ofmatchIndex[i] ≥ N, and log[N].term == currentTerm: set commitIndex = N
			// 更新 commitIndex, 找到 replicate log 中的 Follower(matchIndex) 中的大多数
			// Leader 在计算法定人数（Quorum）时，只对自己 当前任期 的日志进行计数
			// Leader 只能提交自己 Term 内的 log, 从而被动提交 Term 内的 log
			for i := len(rf.log) - 1; i > rf.commitIndex; i-- {
				count := 0
				for j := range rf.peers {
					if rf.matchIndex[j] >= i {
						count++
					}
				}
				if count > len(rf.peers)/2 && rf.log[i].Term == rf.currentTerm {
					rf.commitIndex = i
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
				}
			}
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
			msg.Command = rf.log[rf.lastApplied].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			applyCh <- msg
		}
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次, 则 serverTask 150 执行一次
		// 暂停 150 ms, 等待超时
		ms := 150
		time.Sleep(time.Duration(ms) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	// The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
	rf.log = append(rf.log, LogEntry{
		Term: 0,
	})
	// 统一初始化所有 server nextIndex 和 matchIndex, 当选 Leader 时只需更新值
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log)
		rf.matchIndex[i] = 0
	}
	// DPrintf("server %d readPersist", rf.me)
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())
	// DPrintf("server %d readPersist finihed", rf.me)

	// start ticker goroutine to start elections
	go rf.ticker()

	// 所有服务器开启 serverTask
	go rf.serverTask(applyCh)

	return rf
}

```

```bash
$ make RUN="-run 3C" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3C
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  6.6s #peers 3 #RPCs    80 #Ops    6
--- PASS: TestPersist13C (6.91s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 24.2s #peers 5 #RPCs   532 #Ops   16
--- PASS: TestPersist23C (24.77s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  3.1s #peers 3 #RPCs    40 #Ops    4
--- PASS: TestPersist33C (3.40s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
  ... Passed --  time 44.3s #peers 5 #RPCs  1028 #Ops    2
--- PASS: TestFigure83C (44.90s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time 18.4s #peers 5 #RPCs   480 #Ops  246
--- PASS: TestUnreliableAgree3C (18.93s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
Fatal: one(4107) failed to reach agreement
        /home/zxc/6.5840/src/raft1/test.go:353
        /home/zxc/6.5840/src/raft1/raft_test.go:1026
info: wrote visualization to /tmp/porcupine-1034810643.html
--- FAIL: TestFigure8Unreliable3C (48.79s)
=== RUN   TestReliableChurn3C
Test (3C): churn (reliable network)...
  ... Passed --  time 17.3s #peers 5 #RPCs   490 #Ops    1
--- PASS: TestReliableChurn3C (17.92s)
=== RUN   TestUnreliableChurn3C
Test (3C): unreliable churn (unreliable network)...
  ... Passed --  time 17.0s #peers 5 #RPCs   533 #Ops    1
--- PASS: TestUnreliableChurn3C (17.59s)
FAIL
exit status 1
FAIL    6.5840/raft1    183.225s
make: *** [Makefile:23: raft1] Error 1
```

加入 lastHeartbeat (表示记录最后一次听到 Leader 或授予投票的时间) 和 state (0 表示 Leader, 1 表示 Candidate, 2 表示 Follower) 字段，使用 lastHeartbeat 表示当前 Term 是否已经投票，防止同一个 Term 内多次投票，加入 state 更明确区分当前身份  

处理 log 追加逻辑，之前在循环内每次追加一个日志持久化一次，现在改为追加完统一持久化  

还是有相同问题，不过现在变成偶尔发生  

**Make 函数中初始化顺序错误**  
	在 Make 函数中，先初始化了 nextIndex，然后才调用 readPersist  
	当一个 Leader 崩溃重启后，readPersist 会恢复它之前的日志（假设长度为 100）。但在那之前，代码已经把 nextIndex 全部设为了 1。这意味着 Leader 重启后会尝试从 index 1 开始给所有 Follower 发送日志。虽然 Raft 协议最终能纠正这一点，但在持久化压力测试中，这会导致大量的重复 RPC 和网络拥塞，从而触发 10 秒超时  

**Apply 消息太慢：**  
	lastApplied 检查逻辑就在这个 150ms 的循环里。这意味着即使 Leader 提交了索引，也要等最多 150ms 才会向 applyCh 发送。在测试指令密集的 3C/3D 中，这会堆积大量待处理请求  

```go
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
	// rf.mu.Unlock()
	// DPrintf("server %d persist Encode", rf.me)
	raftstate := w.Bytes()
	rf.persister.Save(raftstate, nil)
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
	// d.Decode(&xxx) 会返回一个 error 对象
	if d.Decode(&currentTerm) != nil ||
		d.Decode(&votedFor) != nil ||
		d.Decode(&log) != nil {
		// 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
		DPrintf("server %d readPersist: decode error!", rf.me)
	} else {
		rf.mu.Lock()
		rf.currentTerm = currentTerm
		rf.votedFor = votedFor
		rf.log = log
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
	DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	// 任期检查（门槛检查）
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
		return
	} else if args.Term > rf.currentTerm {
		// 遇到 Term 比自己大的，转变为 Follower
		rf.votedFor = -1
		rf.persist()
		rf.currentTerm = args.Term
		rf.persist()
		rf.state = 2
	}
	// 投票资格检查（槽位检查）
	if rf.state == 2 && (rf.votedFor == -1 || rf.votedFor == args.CandidateId) {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1 <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			rf.persist()
			DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
			rf.lastHeartbeat = time.Now()
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}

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
	// so follower can redirect clients
	LeaderId int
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
	if args.PrevLogIndex >= len(rf.log) || (args.PrevLogIndex < len(rf.log) && rf.log[args.PrevLogIndex].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log) {
			// 回退一个 Term
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
			idx := args.PrevLogIndex
			// 必须增加 idx > 0 的判断，防止越界到 0 甚至 -1
			for idx > 0 && rf.log[idx].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			// 回退到当前 server log 末尾
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log)
		}
		// DPrintf("reply.ConflictingEntryTerm %d   reply.FirstIndex %d	len(rf.log) %d", reply.ConflictingEntryTerm, reply.FirstIndex, len(rf.log))
		return
	}
	// 解决冲突, 追加新日志
	if args.Entries != nil {
		DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
		DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex].Term, args.PreLogTerm)
	}
	reply.Success = true
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	// 追加 log
	modified := false
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log) && rf.log[index+args.PrevLogIndex+1].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1] // 发现冲突，截断
			modified = true
		}
		if index+args.PrevLogIndex+1 >= len(rf.log) {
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
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)-1)
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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
		rf.matchIndex[rf.me] = len(rf.log) - 1
		index = len(rf.log) - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d", rf.currentTerm, rf.me, command, index)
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
				args.LastLogIndex = len(rf.log) - 1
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
										rf.nextIndex[idx] = len(rf.log)
										rf.matchIndex[idx] = 0
									}
									// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
									rf.matchIndex[rf.me] = len(rf.log) - 1
								}
							} else if rf.currentTerm < reply.Term {
								// 发现 Term 比自己更大的，转变为 Follower
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								// DPrintf("server %d become Follower", rf.me)
								rf.currentTerm = reply.Term
								rf.persist()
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

func (rf *Raft) serverTask(applyCh chan raftapi.ApplyMsg) {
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
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderId = rf.me
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log); jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx])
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
							rf.persist()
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
										rf.nextIndex[target] = idx + 1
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
							// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
							return
						}
					}
				}(idx)
			}
			// If there exists an N such that N > commitIndex, a majority ofmatchIndex[i] ≥ N, and log[N].term == currentTerm: set commitIndex = N
			// 更新 commitIndex, 找到 replicate log 中的 Follower(matchIndex) 中的大多数
			// Leader 在计算法定人数（Quorum）时，只对自己 当前任期 的日志进行计数
			// Leader 只能提交自己 Term 内的 log, 从而被动提交 Term 内的 log
			for i := len(rf.log) - 1; i > rf.commitIndex; i-- {
				count := 0
				for j := range rf.peers {
					if rf.matchIndex[j] >= i {
						count++
					}
				}
				if count > len(rf.peers)/2 && rf.log[i].Term == rf.currentTerm {
					rf.commitIndex = i
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
				}
			}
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
			msg.Command = rf.log[rf.lastApplied].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			applyCh <- msg
		}
		// 领导者每秒发送心跳 RPC 的次数不得超过 10 次, 则 serverTask 150 执行一次
		// 暂停 150 ms, 等待超时
		ms := 150
		time.Sleep(time.Duration(ms) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	rf.state = 2
	rf.lastHeartbeat = time.Now()
	// The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
	rf.log = append(rf.log, LogEntry{
		Term: 0,
	})
	// 统一初始化所有 server nextIndex 和 matchIndex, 当选 Leader 时只需更新值
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log)
		rf.matchIndex[i] = 0
	}
	// DPrintf("server %d readPersist", rf.me)
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())
	// DPrintf("server %d readPersist finihed", rf.me)

	// start ticker goroutine to start elections
	go rf.ticker()

	// 所有服务器开启 serverTask
	go rf.serverTask(applyCh)

	return rf
}

```

在 readPersist 之后，根据恢复后的日志长度初始化 nextIndex  

将 heartbeat 和 replicateLog 与应用日志分开，leaderTask 负责 heartbeat 和 replicateLog，serverTask 负责应用日志  

问题得到解决，正常运行，测试通过，30次连续运行没有再遇到超时  

```go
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
	// rf.mu.Unlock()
	// DPrintf("server %d persist Encode", rf.me)
	raftstate := w.Bytes()
	rf.persister.Save(raftstate, nil)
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
	// d.Decode(&xxx) 会返回一个 error 对象
	if d.Decode(&currentTerm) != nil ||
		d.Decode(&votedFor) != nil ||
		d.Decode(&log) != nil {
		// 通常在 Lab 中，解码失败意味着持久化数据损坏，打印一个错误日志
		DPrintf("server %d readPersist: decode error!", rf.me)
	} else {
		rf.mu.Lock()
		rf.currentTerm = currentTerm
		rf.votedFor = votedFor
		rf.log = log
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
	DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
	// 任期检查（门槛检查）
	if args.Term < rf.currentTerm {
		// 当前服务器 Term 更大，不投票，返回 Term
		reply.Term = rf.currentTerm
		reply.VoteGranted = false
		return
	} else if args.Term > rf.currentTerm {
		// 遇到 Term 比自己大的，转变为 Follower
		rf.votedFor = -1
		rf.persist()
		rf.currentTerm = args.Term
		rf.persist()
		rf.state = 2
	}
	// 投票资格检查（槽位检查）
	if rf.state == 2 && (rf.votedFor == -1 || rf.votedFor == args.CandidateId) {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1 <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			rf.persist()
			DPrintf("term %d server %d vote for %d", args.Term, rf.me, rf.votedFor)
			reply.VoteGranted = true
			rf.lastHeartbeat = time.Now()
		} else {
			reply.VoteGranted = false
		}
	} else {
		// 已经投票，则不投票
		reply.VoteGranted = false
	}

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
	// so follower can redirect clients
	LeaderId int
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
	if args.PrevLogIndex >= len(rf.log) || (args.PrevLogIndex < len(rf.log) && rf.log[args.PrevLogIndex].Term != args.PreLogTerm) {
		// Reply false if log doesn’t contain an entry at prevLogIndex whose term matches prevLogTerm
		reply.Success = false
		reply.Term = rf.currentTerm
		// 快速回退优化
		// 当前 server Log 长度不大于 Leader Log
		if args.PrevLogIndex < len(rf.log) {
			// 回退一个 Term
			reply.ConflictingEntryTerm = rf.log[args.PrevLogIndex].Term
			idx := args.PrevLogIndex
			// 必须增加 idx > 0 的判断，防止越界到 0 甚至 -1
			for idx > 0 && rf.log[idx].Term == reply.ConflictingEntryTerm {
				idx--
			}
			reply.FirstIndex = idx + 1
		} else {
			// 回退到当前 server log 末尾
			reply.ConflictingEntryTerm = -1
			reply.FirstIndex = len(rf.log)
		}
		// DPrintf("reply.ConflictingEntryTerm %d   reply.FirstIndex %d	len(rf.log) %d", reply.ConflictingEntryTerm, reply.FirstIndex, len(rf.log))
		return
	}
	// 解决冲突, 追加新日志
	if args.Entries != nil {
		DPrintf("Leader %d Append Entries to server %d finished", args.LeaderId, rf.me)
		DPrintf("PrevLogIndex %d len(rf.log) %d rf.log[args.PrevLogIndex].Term %d args.PreLogTerm %d", args.PrevLogIndex, len(rf.log), rf.log[args.PrevLogIndex].Term, args.PreLogTerm)
	}
	reply.Success = true
	// If an existing entry conflicts with a new one (same index but different terms), delete the existing entry and all that follow it
	// Append any new entries not already in the log
	// 追加 log
	modified := false
	for index, entry := range args.Entries {
		if index+args.PrevLogIndex+1 < len(rf.log) && rf.log[index+args.PrevLogIndex+1].Term != entry.Term {
			rf.log = rf.log[:index+args.PrevLogIndex+1] // 发现冲突，截断
			modified = true
		}
		if index+args.PrevLogIndex+1 >= len(rf.log) {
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
		rf.commitIndex = min(args.LeaderCommit, len(rf.log)-1)
	}
}

func (rf *Raft) sendAppendEntries(server int, args *AppendEntriesArgs, reply *AppendEntriesReply) bool {
	ok := rf.peers[server].Call("Raft.AppendEntries", args, reply)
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
		rf.matchIndex[rf.me] = len(rf.log) - 1
		index = len(rf.log) - 1
		DPrintf("Term %d Start Leader %d Command %d idx %d", rf.currentTerm, rf.me, command, index)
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
				args.LastLogIndex = len(rf.log) - 1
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
										rf.nextIndex[idx] = len(rf.log)
										rf.matchIndex[idx] = 0
									}
									// 把 leader 自身的 matchIndex 设为 len(rf.log)-1
									rf.matchIndex[rf.me] = len(rf.log) - 1
								}
							} else if rf.currentTerm < reply.Term {
								// 发现 Term 比自己更大的，转变为 Follower
								// If RPC request or response contains term T > currentTerm: set currentTerm = T, convert to follower
								// DPrintf("server %d become Follower", rf.me)
								rf.currentTerm = reply.Term
								rf.persist()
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
				args := new(AppendEntriesArgs)
				args.Term = rf.currentTerm
				args.LeaderId = rf.me
				args.LeaderCommit = rf.commitIndex
				args.PrevLogIndex = rf.nextIndex[idx] - 1
				args.PreLogTerm = rf.log[args.PrevLogIndex].Term
				// 当前 log 大于 Follower 的log, 则 replicateLog, 否则 heartbeat
				if len(rf.log)-1 >= rf.nextIndex[idx] {
					// Follower 的 log 和自己不符合，发送 Leader 的 log
					for jdx := rf.nextIndex[idx]; jdx < len(rf.log); jdx++ {
						args.Entries = append(args.Entries, rf.log[jdx])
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
							rf.persist()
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
										rf.nextIndex[target] = idx + 1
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
							// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
							return
						}
					}
				}(idx)
			}
			// If there exists an N such that N > commitIndex, a majority ofmatchIndex[i] ≥ N, and log[N].term == currentTerm: set commitIndex = N
			// 更新 commitIndex, 找到 replicate log 中的 Follower(matchIndex) 中的大多数
			// Leader 在计算法定人数（Quorum）时，只对自己 当前任期 的日志进行计数
			// Leader 只能提交自己 Term 内的 log, 从而被动提交 Term 内的 log
			for i := len(rf.log) - 1; i > rf.commitIndex; i-- {
				count := 0
				for j := range rf.peers {
					if rf.matchIndex[j] >= i {
						count++
					}
				}
				if count > len(rf.peers)/2 && rf.log[i].Term == rf.currentTerm {
					rf.commitIndex = i
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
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

func (rf *Raft) serverTask(applyCh chan raftapi.ApplyMsg) {
	for true {
		rf.mu.Lock()
		// All Servers:
		// If commitIndex > lastApplied: increment lastApplied, apply log[lastApplied] to state machine
		// 所有服务器发现已经提交但是未应用 log 应用
		msgs := []raftapi.ApplyMsg{}
		for rf.commitIndex > rf.lastApplied {
			rf.lastApplied++
			var msg raftapi.ApplyMsg
			msg.CommandValid = true
			// 只放 Command
			msg.Command = rf.log[rf.lastApplied].Command
			msg.CommandIndex = rf.lastApplied
			msgs = append(msgs, msg)
			DPrintf("Term %d server %d Applied %d Command %d CommandTerm %d", rf.currentTerm, rf.me, rf.lastApplied, msg.Command, rf.log[rf.lastApplied].Term)
		}
		rf.mu.Unlock()
		// 不要在持锁时向管道发送数据
		// 如果 applyCh 缓冲区满了（测试框架处理慢了点），这一行会阻塞。因为你拿着 rf.mu 锁，其他的 RPC 处理函数（如 AppendEntries）也无法获取锁，整个节点就彻底锁死了
		for _, msg := range msgs {
			applyCh <- msg
		}
		// 暂停 50~100 ms, 等待超时
		ms := 50 + (rand.Int63() % 50)
		time.Sleep(time.Duration(ms) * time.Millisecond)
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
	rf.commitIndex = 0
	rf.lastApplied = 0
	// 最开始为 未投票的 Follower
	rf.votedFor = -1
	rf.state = 2
	rf.lastHeartbeat = time.Now()
	// The Raft paper views the log as 1-indexed, but we suggest that you implement it as 0-indexed, starting with a dummy entry at index=0 that has term 0. That allows the very first AppendEntries RPC to contain 0 as PrevLogIndex, and be a valid index into the log
	rf.log = append(rf.log, LogEntry{
		Term: 0,
	})

	// DPrintf("server %d readPersist", rf.me)
	// initialize from state persisted before a crash
	rf.readPersist(persister.ReadRaftState())
	// DPrintf("server %d readPersist finihed", rf.me)

	// 根据恢复后的日志长度初始化 nextIndex
	// 统一初始化所有 server nextIndex 和 matchIndex, 当选 Leader 时只需更新值
	rf.nextIndex = make([]int, len(rf.peers))
	rf.matchIndex = make([]int, len(rf.peers))
	for i := range rf.peers {
		rf.nextIndex[i] = len(rf.log)
		rf.matchIndex[i] = 0
	}

	// start ticker goroutine to start elections
	go rf.ticker()

	// 所有服务器开启 leaderTask 和 serverTask
	go rf.leaderTask()
	go rf.serverTask(applyCh)

	return rf
}

```

```bash
$ make RUN="-run 3C" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3C
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  6.2s #peers 3 #RPCs    76 #Ops    6
--- PASS: TestPersist13C (6.49s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 19.8s #peers 5 #RPCs   420 #Ops   16
--- PASS: TestPersist23C (20.34s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  3.0s #peers 3 #RPCs    42 #Ops    4
--- PASS: TestPersist33C (3.32s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
  ... Passed --  time 44.2s #peers 5 #RPCs   760 #Ops    2
--- PASS: TestFigure83C (44.74s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time 13.1s #peers 5 #RPCs   420 #Ops  246
--- PASS: TestUnreliableAgree3C (13.77s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
  ... Passed --  time 43.4s #peers 5 #RPCs  3352 #Ops    2
--- PASS: TestFigure8Unreliable3C (43.94s)
=== RUN   TestReliableChurn3C
Test (3C): churn (reliable network)...
  ... Passed --  time 17.1s #peers 5 #RPCs   624 #Ops    1
--- PASS: TestReliableChurn3C (17.69s)
=== RUN   TestUnreliableChurn3C
Test (3C): unreliable churn (unreliable network)...
  ... Passed --  time 17.3s #peers 5 #RPCs   468 #Ops    1
--- PASS: TestUnreliableChurn3C (17.81s)
PASS
ok      6.5840/raft1    169.147s
```

## Part 3D: log compaction

### 通过测试代码

```go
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

	applyCh chan raftapi.ApplyMsg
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
		rf.persist()
		rf.state = 2
	}
	// 投票资格检查（槽位检查）
	if rf.state == 2 && (rf.votedFor == -1 || rf.votedFor == args.CandidateId) {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1+rf.X <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			rf.persist()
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
			rf.persist()
		}
		reply.Term = rf.currentTerm
	}
	// 过时的 snapshot
	if args.LastIncludeIndex <= rf.X {
		rf.mu.Unlock()
		return
	}
	// Write data into snapshot file
	// Save snapshot file, discard any existing or partial snapshot with a smaller index
	rf.snapShot = args.Data
	rf.lastApplied = max(rf.lastApplied, args.LastIncludeIndex)
	rf.commitIndex = max(rf.commitIndex, args.LastIncludeIndex)
	rf.persist()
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
								// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				}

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
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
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
		// 暂停 50~100 ms, 等待超时
		ms := 50 + (rand.Int63() % 50)
		time.Sleep(time.Duration(ms) * time.Millisecond)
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

```bash
$ make RUN="-run 3D" raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race -run 3D
=== RUN   TestSnapshotBasic3D
Test (3D): snapshots basic (reliable network)...
  ... Passed --  time 12.5s #peers 3 #RPCs   200 #Ops   31
--- PASS: TestSnapshotBasic3D (12.86s)
=== RUN   TestSnapshotInstall3D
Test (3D): install snapshots (disconnect) (reliable network)...
  ... Passed --  time 100.1s #peers 3 #RPCs  1788 #Ops   91
--- PASS: TestSnapshotInstall3D (100.45s)
=== RUN   TestSnapshotInstallUnreliable3D
Test (3D): install snapshots (disconnect) (unreliable network)...

  ... Passed --  time 110.9s #peers 3 #RPCs  1980 #Ops   91
--- PASS: TestSnapshotInstallUnreliable3D (111.21s)
=== RUN   TestSnapshotInstallCrash3D
Test (3D): install snapshots (crash) (reliable network)...
  ... Passed --  time 60.0s #peers 3 #RPCs   894 #Ops   91
--- PASS: TestSnapshotInstallCrash3D (60.37s)
=== RUN   TestSnapshotInstallUnCrash3D
Test (3D): install snapshots (crash) (unreliable network)...
  ... Passed --  time 67.8s #peers 3 #RPCs   978 #Ops   91
--- PASS: TestSnapshotInstallUnCrash3D (68.11s)
=== RUN   TestSnapshotAllCrash3D
Test (3D): crash and restart all servers (unreliable network)...
  ... Passed --  time 27.7s #peers 3 #RPCs   400 #Ops   57
--- PASS: TestSnapshotAllCrash3D (28.08s)
=== RUN   TestSnapshotInit3D
Test (3D): snapshot initialization after crash (unreliable network)...
  ... Passed --  time  7.3s #peers 3 #RPCs   100 #Ops   14
--- PASS: TestSnapshotInit3D (7.64s)
PASS
ok      6.5840/raft1    389.749s
```

## 整体测试

### 通过测试代码

```go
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
								// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				}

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

```bash
$ make raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race
=== RUN   TestInitialElection3A
Test (3A): initial election (reliable network)...
  ... Passed --  time  3.0s #peers 3 #RPCs    46 #Ops    0
--- PASS: TestInitialElection3A (3.36s)
=== RUN   TestReElection3A
Test (3A): election after network failure (reliable network)...
  ... Passed --  time  4.9s #peers 3 #RPCs   106 #Ops    0
--- PASS: TestReElection3A (5.23s)
=== RUN   TestManyElections3A
Test (3A): multiple elections (reliable network)...
  ... Passed --  time  5.5s #peers 7 #RPCs   438 #Ops    0
--- PASS: TestManyElections3A (6.24s)
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  0.9s #peers 3 #RPCs    20 #Ops    3
--- PASS: TestBasicAgree3B (1.26s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  3.2s #peers 3 #RPCs    70 #Ops   11
--- PASS: TestRPCBytes3B (3.51s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  4.8s #peers 3 #RPCs   104 #Ops    3
--- PASS: TestFollowerFailure3B (5.10s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  5.5s #peers 3 #RPCs   164 #Ops    3
--- PASS: TestLeaderFailure3B (5.84s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time  6.3s #peers 3 #RPCs   122 #Ops    7
--- PASS: TestFailAgree3B (6.66s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  3.5s #peers 5 #RPCs   180 #Ops    2
--- PASS: TestFailNoAgree3B (4.07s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  0.7s #peers 3 #RPCs    20 #Ops    0
--- PASS: TestConcurrentStarts3B (1.01s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  5.0s #peers 3 #RPCs   134 #Ops    4
--- PASS: TestRejoin3B (5.30s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
  ... Passed --  time 32.0s #peers 5 #RPCs  2996 #Ops  102
--- PASS: TestBackup3B (32.53s)
=== RUN   TestCount3B
Test (3B): RPC counts aren't too high (reliable network)...
  ... Passed --  time  2.4s #peers 3 #RPCs    60 #Ops    0
--- PASS: TestCount3B (2.70s)
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  5.1s #peers 3 #RPCs    80 #Ops    6
--- PASS: TestPersist13C (5.40s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 17.4s #peers 5 #RPCs   424 #Ops   16
--- PASS: TestPersist23C (17.95s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  2.6s #peers 3 #RPCs    42 #Ops    4
--- PASS: TestPersist33C (2.90s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
  ... Passed --  time 42.0s #peers 5 #RPCs   884 #Ops    2
--- PASS: TestFigure83C (42.58s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time  6.6s #peers 5 #RPCs  1196 #Ops  246
--- PASS: TestUnreliableAgree3C (7.16s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
  ... Passed --  time 43.6s #peers 5 #RPCs 10000 #Ops    2
--- PASS: TestFigure8Unreliable3C (44.23s)
=== RUN   TestReliableChurn3C
Test (3C): churn (reliable network)...
  ... Passed --  time 16.6s #peers 5 #RPCs  1920 #Ops    1
--- PASS: TestReliableChurn3C (17.25s)
=== RUN   TestUnreliableChurn3C
Test (3C): unreliable churn (unreliable network)...
  ... Passed --  time 16.8s #peers 5 #RPCs  1804 #Ops    1
--- PASS: TestUnreliableChurn3C (17.35s)
=== RUN   TestSnapshotBasic3D
Test (3D): snapshots basic (reliable network)...
  ... Passed --  time  8.5s #peers 3 #RPCs   618 #Ops   31
--- PASS: TestSnapshotBasic3D (8.87s)
=== RUN   TestSnapshotInstall3D
Test (3D): install snapshots (disconnect) (reliable network)...
  ... Passed --  time 62.4s #peers 3 #RPCs  1772 #Ops   91
--- PASS: TestSnapshotInstall3D (62.73s)
=== RUN   TestSnapshotInstallUnreliable3D
Test (3D): install snapshots (disconnect) (unreliable network)...
  ... Passed --  time 75.4s #peers 3 #RPCs  2036 #Ops   91
--- PASS: TestSnapshotInstallUnreliable3D (75.73s)
=== RUN   TestSnapshotInstallCrash3D
Test (3D): install snapshots (crash) (reliable network)...
  ... Passed --  time 46.7s #peers 3 #RPCs  1376 #Ops   91
--- PASS: TestSnapshotInstallCrash3D (47.02s)
=== RUN   TestSnapshotInstallUnCrash3D
Test (3D): install snapshots (crash) (unreliable network)...
  ... Passed --  time 52.6s #peers 3 #RPCs  1440 #Ops   91
--- PASS: TestSnapshotInstallUnCrash3D (52.97s)
=== RUN   TestSnapshotAllCrash3D
Test (3D): crash and restart all servers (unreliable network)...
  ... Passed --  time 20.0s #peers 3 #RPCs   396 #Ops   60
--- PASS: TestSnapshotAllCrash3D (20.31s)
=== RUN   TestSnapshotInit3D
Test (3D): snapshot initialization after crash (unreliable network)...
  ... Passed --  time  5.3s #peers 3 #RPCs    94 #Ops   14
--- PASS: TestSnapshotInit3D (5.68s)
PASS
ok      6.5840/raft1    511.987s
```

```bash
$ time make raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race
=== RUN   TestInitialElection3A
Test (3A): initial election (reliable network)...
  ... Passed --  time  3.1s #peers 3 #RPCs    46 #Ops    0
--- PASS: TestInitialElection3A (3.41s)
=== RUN   TestReElection3A
Test (3A): election after network failure (reliable network)...
  ... Passed --  time  4.5s #peers 3 #RPCs   102 #Ops    0
--- PASS: TestReElection3A (4.87s)
=== RUN   TestManyElections3A
Test (3A): multiple elections (reliable network)...
  ... Passed --  time  6.1s #peers 7 #RPCs   480 #Ops    0
--- PASS: TestManyElections3A (6.98s)
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  1.1s #peers 3 #RPCs    20 #Ops    3
--- PASS: TestBasicAgree3B (1.45s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  3.0s #peers 3 #RPCs    68 #Ops   11
--- PASS: TestRPCBytes3B (3.36s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  4.9s #peers 3 #RPCs   108 #Ops    3
--- PASS: TestFollowerFailure3B (5.21s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  5.4s #peers 3 #RPCs   170 #Ops    3
--- PASS: TestLeaderFailure3B (5.73s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time  6.3s #peers 3 #RPCs   114 #Ops    7
--- PASS: TestFailAgree3B (6.64s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  3.4s #peers 5 #RPCs   176 #Ops    2
--- PASS: TestFailNoAgree3B (4.00s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  0.8s #peers 3 #RPCs    22 #Ops    0
--- PASS: TestConcurrentStarts3B (1.16s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  4.7s #peers 3 #RPCs   132 #Ops    4
--- PASS: TestRejoin3B (5.06s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
  ... Passed --  time 32.3s #peers 5 #RPCs  3004 #Ops  102
--- PASS: TestBackup3B (32.86s)
=== RUN   TestCount3B
Test (3B): RPC counts aren't too high (reliable network)...
  ... Passed --  time  2.4s #peers 3 #RPCs    60 #Ops    0
--- PASS: TestCount3B (2.71s)
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  5.0s #peers 3 #RPCs    76 #Ops    6
--- PASS: TestPersist13C (5.40s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 16.7s #peers 5 #RPCs   408 #Ops   16
--- PASS: TestPersist23C (17.26s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  2.3s #peers 3 #RPCs    40 #Ops    4
--- PASS: TestPersist33C (2.68s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
  ... Passed --  time 39.2s #peers 5 #RPCs   823 #Ops    2
--- PASS: TestFigure83C (39.71s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time  8.6s #peers 5 #RPCs  1284 #Ops  246
--- PASS: TestUnreliableAgree3C (9.26s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
  ... Passed --  time 39.7s #peers 5 #RPCs  9512 #Ops    2
--- PASS: TestFigure8Unreliable3C (40.26s)
=== RUN   TestReliableChurn3C
Test (3C): churn (reliable network)...
  ... Passed --  time 17.1s #peers 5 #RPCs  1764 #Ops    1
--- PASS: TestReliableChurn3C (17.62s)
=== RUN   TestUnreliableChurn3C
Test (3C): unreliable churn (unreliable network)...
  ... Passed --  time 16.6s #peers 5 #RPCs  1672 #Ops    1
--- PASS: TestUnreliableChurn3C (17.20s)
=== RUN   TestSnapshotBasic3D
Test (3D): snapshots basic (reliable network)...
  ... Passed --  time  8.4s #peers 3 #RPCs   558 #Ops   31
--- PASS: TestSnapshotBasic3D (8.77s)
=== RUN   TestSnapshotInstall3D
Test (3D): install snapshots (disconnect) (reliable network)...
  ... Passed --  time 51.0s #peers 3 #RPCs  1556 #Ops   91
--- PASS: TestSnapshotInstall3D (51.29s)
=== RUN   TestSnapshotInstallUnreliable3D
Test (3D): install snapshots (disconnect) (unreliable network)...
  ... Passed --  time 72.1s #peers 3 #RPCs  1966 #Ops   91
--- PASS: TestSnapshotInstallUnreliable3D (72.43s)
=== RUN   TestSnapshotInstallCrash3D
Test (3D): install snapshots (crash) (reliable network)...
  ... Passed --  time 45.5s #peers 3 #RPCs  1354 #Ops   91
--- PASS: TestSnapshotInstallCrash3D (45.88s)
=== RUN   TestSnapshotInstallUnCrash3D
Test (3D): install snapshots (crash) (unreliable network)...
  ... Passed --  time 53.2s #peers 3 #RPCs  1354 #Ops   91
--- PASS: TestSnapshotInstallUnCrash3D (53.54s)
=== RUN   TestSnapshotAllCrash3D
Test (3D): crash and restart all servers (unreliable network)...
  ... Passed --  time 21.4s #peers 3 #RPCs   424 #Ops   61
--- PASS: TestSnapshotAllCrash3D (21.74s)
=== RUN   TestSnapshotInit3D
Test (3D): snapshot initialization after crash (unreliable network)...
  ... Passed --  time  5.4s #peers 3 #RPCs   100 #Ops   14
--- PASS: TestSnapshotInit3D (5.73s)
PASS
ok      6.5840/raft1    493.238s

real    7m35.885s
user    1m38.681s
sys     0m28.264s
```

### 错误分析

超时  

```go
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

	applyCh chan raftapi.ApplyMsg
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
		rf.persist()
		rf.state = 2
	}
	// 投票资格检查（槽位检查）
	if rf.state == 2 && (rf.votedFor == -1 || rf.votedFor == args.CandidateId) {
		// 未投票，或者之前投过
		// 日志安全性检查（核心锁死逻辑）
		if rf.log[len(rf.log)-1].Term < args.LastLogTerm || (rf.log[len(rf.log)-1].Term == args.LastLogTerm && len(rf.log)-1+rf.X <= args.LastLogIndex) {
			// 日志不新于 Candidate, 则投票
			rf.votedFor = args.CandidateId
			rf.persist()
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
			rf.persist()
		}
		reply.Term = rf.currentTerm
	}
	// 过时的 snapshot
	if args.LastIncludeIndex <= rf.X {
		rf.mu.Unlock()
		return
	}
	// Write data into snapshot file
	// Save snapshot file, discard any existing or partial snapshot with a smaller index
	rf.snapShot = args.Data
	rf.lastApplied = max(rf.lastApplied, args.LastIncludeIndex)
	rf.commitIndex = max(rf.commitIndex, args.LastIncludeIndex)
	rf.persist()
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
								// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				}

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
					DPrintf("Term %d Leader commit %d", rf.currentTerm, rf.commitIndex)
					break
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
		// 暂停 50~100 ms, 等待超时
		ms := 50 + (rand.Int63() % 50)
		time.Sleep(time.Duration(ms) * time.Millisecond)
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

```bash
$ make raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race
=== RUN   TestInitialElection3A
Test (3A): initial election (reliable network)...
  ... Passed --  time  3.0s #peers 3 #RPCs    46 #Ops    0
--- PASS: TestInitialElection3A (3.38s)
=== RUN   TestReElection3A
Test (3A): election after network failure (reliable network)...
  ... Passed --  time  4.9s #peers 3 #RPCs   106 #Ops    0
--- PASS: TestReElection3A (5.22s)
=== RUN   TestManyElections3A
Test (3A): multiple elections (reliable network)...
  ... Passed --  time  6.2s #peers 7 #RPCs   540 #Ops    0
--- PASS: TestManyElections3A (6.97s)
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  1.3s #peers 3 #RPCs    20 #Ops    3
--- PASS: TestBasicAgree3B (1.65s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  4.4s #peers 3 #RPCs    68 #Ops   11
--- PASS: TestRPCBytes3B (4.78s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  5.3s #peers 3 #RPCs   104 #Ops    3
--- PASS: TestFollowerFailure3B (5.68s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  5.8s #peers 3 #RPCs   166 #Ops    3
--- PASS: TestLeaderFailure3B (6.08s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time  7.2s #peers 3 #RPCs   126 #Ops    7
--- PASS: TestFailAgree3B (7.58s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  4.0s #peers 5 #RPCs   172 #Ops    2
--- PASS: TestFailNoAgree3B (4.58s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  0.8s #peers 3 #RPCs    12 #Ops    0
--- PASS: TestConcurrentStarts3B (1.15s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  5.4s #peers 3 #RPCs   128 #Ops    4
--- PASS: TestRejoin3B (5.74s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
  ... Passed --  time 44.9s #peers 5 #RPCs  3096 #Ops  102
--- PASS: TestBackup3B (45.47s)
=== RUN   TestCount3B
Test (3B): RPC counts aren't too high (reliable network)...
  ... Passed --  time  2.5s #peers 3 #RPCs    40 #Ops    0
--- PASS: TestCount3B (2.85s)
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  6.3s #peers 3 #RPCs    82 #Ops    6
--- PASS: TestPersist13C (6.61s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 20.3s #peers 5 #RPCs   436 #Ops   16
--- PASS: TestPersist23C (20.80s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  3.2s #peers 3 #RPCs    40 #Ops    4
--- PASS: TestPersist33C (3.50s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
  ... Passed --  time 47.8s #peers 5 #RPCs   823 #Ops    2
--- PASS: TestFigure83C (48.37s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time 15.1s #peers 5 #RPCs   484 #Ops  246
--- PASS: TestUnreliableAgree3C (15.70s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
  ... Passed --  time 42.7s #peers 5 #RPCs  3140 #Ops    2
--- PASS: TestFigure8Unreliable3C (43.28s)
=== RUN   TestReliableChurn3C
Test (3C): churn (reliable network)...
  ... Passed --  time 17.2s #peers 5 #RPCs  1044 #Ops    1
--- PASS: TestReliableChurn3C (17.72s)
=== RUN   TestUnreliableChurn3C
Test (3C): unreliable churn (unreliable network)...
  ... Passed --  time 17.1s #peers 5 #RPCs   560 #Ops    1
--- PASS: TestUnreliableChurn3C (17.66s)
=== RUN   TestSnapshotBasic3D
Test (3D): snapshots basic (reliable network)...
  ... Passed --  time 12.9s #peers 3 #RPCs   208 #Ops   31
--- PASS: TestSnapshotBasic3D (13.19s)
=== RUN   TestSnapshotInstall3D
Test (3D): install snapshots (disconnect) (reliable network)...
  ... Passed --  time 98.1s #peers 3 #RPCs  1762 #Ops   91
--- PASS: TestSnapshotInstall3D (98.44s)
=== RUN   TestSnapshotInstallUnreliable3D
Test (3D): install snapshots (disconnect) (unreliable network)...
  ... Passed --  time 105.6s #peers 3 #RPCs  1914 #Ops   91
--- PASS: TestSnapshotInstallUnreliable3D (105.90s)
=== RUN   TestSnapshotInstallCrash3D
Test (3D): install snapshots (crash) (reliable network)...
  ... Passed --  time 59.6s #peers 3 #RPCs   888 #Ops   91
--- PASS: TestSnapshotInstallCrash3D (59.92s)
=== RUN   TestSnapshotInstallUnCrash3D
Test (3D): install snapshots (crash) (unreliable network)...
panic: test timed out after 10m0s
        running tests:
                TestSnapshotInstallUnCrash3D (48s)

goroutine 62568 [running]:
testing.(*M).startAlarm.func1()
        /usr/local/go/src/testing/testing.go:2802 +0x605
created by time.goFunc
        /usr/local/go/src/time/sleep.go:215 +0x45

goroutine 1 [chan receive]:
testing.(*T).Run(0xc00001cd88, {0x8d11bc, 0x1c}, 0x8e6998)
        /usr/local/go/src/testing/testing.go:2109 +0xb3e
testing.runTests.func1(0xc00001cd88)
        /usr/local/go/src/testing/testing.go:2585 +0x86
testing.tRunner(0xc00001cd88, 0xc0000cdad0)
        /usr/local/go/src/testing/testing.go:2036 +0x21d
testing.runTests({0x8c836a, 0x6}, {0x8ca405, 0xc}, 0xc000016540, {0xb997e0, 0x1c, 0x1c}, {0xc27499795da63e6b, 0x8bb2de24b9, ...})
        /usr/local/go/src/testing/testing.go:2583 +0x9ea
testing.(*M).Run(0xc0000d4a00)
        /usr/local/go/src/testing/testing.go:2443 +0xf4c
main.main()
        _testmain.go:100 +0x165

goroutine 8 [syscall, 9 minutes]:
os/signal.signal_recv()
        /usr/local/go/src/runtime/sigqueue.go:152 +0x98
os/signal.loop()
        /usr/local/go/src/os/signal/signal_unix.go:23 +0x1d
created by os/signal.Notify.func1.1 in goroutine 1
        /usr/local/go/src/os/signal/signal.go:152 +0x47

goroutine 9 [chan receive, 9 minutes]:
6.5840/tester1.captureSignal.func1()
        /home/zxc/6.5840/src/tester1/annotation.go:589 +0x75
created by 6.5840/tester1.captureSignal in goroutine 1
        /home/zxc/6.5840/src/tester1/annotation.go:588 +0xfd

goroutine 62298 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc000578e00, 0xc000077240)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc000077240?}, {0x8c7ffe, 0x4}, {0xc000173ad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0x14d?}, {0xc000173ad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0002ca0e2, 0x7}, {{0x853440, 0xc000376fa0}, {0xc0002ca0d8, 0x11}, {0xc000330420, 0x14d, 0x14d}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc000173e48?}, {{0x853440, 0xc000376fa0}, {0xc0002ca0d8, 0x11}, {0xc000330420, 0x14d, 0x14d}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0002ca0d8, 0x11}, {0xc0002ca060, 0x14}, {0xc000330420, 0x14d, 0x14d})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc00031a680, 0x194, 0x194})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x2f, {0xc00031a680, 0x194, 0x194})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62284 [IO wait]:
internal/poll.runtime_pollWait(0x72d40447ca00, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0001ec3a0, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Read(0xc0001ec380, {0xc0004d6000, 0x10000, 0x10000})
        /usr/local/go/src/internal/poll/fd_unix.go:165 +0x499
net.(*netFD).Read(0xc0001ec380, {0xc0004d6000, 0x10000, 0x10000})
        /usr/local/go/src/net/fd_posix.go:68 +0x4b
net.(*conn).Read(0xc0003883d8, {0xc0004d6000, 0x10000, 0x10000})
        /usr/local/go/src/net/net.go:196 +0xad
bufio.(*Reader).Read(0xc0004f2cc0, {0xc0002f395c, 0x4, 0x4})
        /usr/local/go/src/bufio/bufio.go:245 +0x4b8
io.ReadAtLeast({0x8ebc60, 0xc0004f2cc0}, {0xc0002f395c, 0x4, 0x4}, 0x4)
        /usr/local/go/src/io/io.go:335 +0xd1
io.ReadFull(...)
        /usr/local/go/src/io/io.go:354
encoding/binary.Read({0x8ebc60, 0xc0004f2cc0}, {0x8f2c70, 0xbbf3c0}, {0x846200, 0xc00036de60})
        /usr/local/go/src/encoding/binary/binary.go:262 +0xb7
6.5840/tester1/demux.(*transport).ReadCall(0xc0003434a0)
        /home/zxc/6.5840/src/tester1/demux/transport.go:50 +0x85
6.5840/tester1/demux.(*DemuxSrv).reader(0xc0006966e0)
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:51 +0x63
created by 6.5840/tester1/demux.NewDemuxSrv in goroutine 59846
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:33 +0x369

goroutine 62476 [IO wait]:
internal/poll.runtime_pollWait(0x72d40447be00, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0004ee4a0, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Read(0xc0004ee480, {0xc000564000, 0x10000, 0x10000})
        /usr/local/go/src/internal/poll/fd_unix.go:165 +0x499
net.(*netFD).Read(0xc0004ee480, {0xc000564000, 0x10000, 0x10000})
        /usr/local/go/src/net/fd_posix.go:68 +0x4b
net.(*conn).Read(0xc0004b4d88, {0xc000564000, 0x10000, 0x10000})
        /usr/local/go/src/net/net.go:196 +0xad
bufio.(*Reader).Read(0xc000118780, {0xc00046456c, 0x4, 0x4})
        /usr/local/go/src/bufio/bufio.go:245 +0x4b8
io.ReadAtLeast({0x8ebc60, 0xc000118780}, {0xc00046456c, 0x4, 0x4}, 0x4)
        /usr/local/go/src/io/io.go:335 +0xd1
io.ReadFull(...)
        /usr/local/go/src/io/io.go:354
encoding/binary.Read({0x8ebc60, 0xc000118780}, {0x8f2c70, 0xbbf3c0}, {0x846200, 0xc000285ec8})
        /usr/local/go/src/encoding/binary/binary.go:262 +0xb7
6.5840/tester1/demux.(*transport).ReadCall(0xc000416c30)
        /home/zxc/6.5840/src/tester1/demux/transport.go:50 +0x85
6.5840/tester1/demux.(*DemuxClnt).reader(0xc0000d0a50)
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:68 +0x68
created by 6.5840/tester1/demux.NewDemuxClnt in goroutine 59844
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:45 +0x365

goroutine 62501 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc00032ae40, 0xc00034f760)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc00034f760?}, {0x8c7ffe, 0x4}, {0xc0001c3ad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0xd71?}, {0xc0001c3ad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0001c8232, 0x7}, {{0x853440, 0xc000475910}, {0xc0001c8228, 0x11}, {0xc000162880, 0xd71, 0xd71}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc0001c3e48?}, {{0x853440, 0xc000475910}, {0xc0001c8228, 0x11}, {0xc000162880, 0xd71, 0xd71}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0001c8228, 0x11}, {0xc0002ca060, 0x14}, {0xc000162880, 0xd71, 0xd71})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc000159000, 0xdb8, 0xdb8})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x4e, {0xc000159000, 0xdb8, 0xdb8})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62342 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc000374a40, 0xc00034e820)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc00034e820?}, {0x8c7ffe, 0x4}, {0xc0002e7ad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0xd4?}, {0xc0002e7ad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0001c8322, 0x7}, {{0x853440, 0xc000314b20}, {0xc0001c8318, 0x11}, {0xc0002c0000, 0xd4, 0xd4}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc0002e7e48?}, {{0x853440, 0xc000314b20}, {0xc0001c8318, 0x11}, {0xc0002c0000, 0xd4, 0xd4}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0001c8318, 0x11}, {0xc0002ca060, 0x14}, {0xc0002c0000, 0xd4, 0xd4})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc0000d6240, 0x119, 0x119})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x22, {0xc0000d6240, 0x119, 0x119})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62529 [IO wait]:
internal/poll.runtime_pollWait(0x72d40447c600, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0001ec4a0, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Read(0xc0001ec480, {0xc000442000, 0x10000, 0x10000})
        /usr/local/go/src/internal/poll/fd_unix.go:165 +0x499
net.(*netFD).Read(0xc0001ec480, {0xc000442000, 0x10000, 0x10000})
        /usr/local/go/src/net/fd_posix.go:68 +0x4b
net.(*conn).Read(0xc000388ae0, {0xc000442000, 0x10000, 0x10000})
        /usr/local/go/src/net/net.go:196 +0xad
bufio.(*Reader).Read(0xc0002c6fc0, {0xc0002f3d8c, 0x4, 0x4})
        /usr/local/go/src/bufio/bufio.go:245 +0x4b8
io.ReadAtLeast({0x8ebc60, 0xc0002c6fc0}, {0xc0002f3d8c, 0x4, 0x4}, 0x4)
        /usr/local/go/src/io/io.go:335 +0xd1
io.ReadFull(...)
        /usr/local/go/src/io/io.go:354
encoding/binary.Read({0x8ebc60, 0xc0002c6fc0}, {0x8f2c70, 0xbbf3c0}, {0x846200, 0xc0001bde60})
        /usr/local/go/src/encoding/binary/binary.go:262 +0xb7
6.5840/tester1/demux.(*transport).ReadCall(0xc0002808d0)
        /home/zxc/6.5840/src/tester1/demux/transport.go:50 +0x85
6.5840/tester1/demux.(*DemuxSrv).reader(0xc000b44690)
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:51 +0x63
created by 6.5840/tester1/demux.NewDemuxSrv in goroutine 59846
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:33 +0x369

goroutine 62588 [sleep]:
time.Sleep(0x5b8d80)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/labrpc.(*Network).processReq(0xc000696550, {{0x853440, 0xc0003b6330}, {0xc0000244c8, 0x12}, {0xc00062c3c0, 0xb1, 0xb1}, 0xc00021e770})
        /home/zxc/6.5840/src/labrpc/labrpc.go:299 +0x117
created by 6.5840/labrpc.MakeNetwork.func1 in goroutine 59845
        /home/zxc/6.5840/src/labrpc/labrpc.go:215 +0x7b

goroutine 62205 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc000214f80, 0xc0004a2f40)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc0004a2f40?}, {0x8c7ffe, 0x4}, {0xc0004ffad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0xcd2?}, {0xc0004ffad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0003a00e2, 0x7}, {{0x853440, 0xc000474fa0}, {0xc0003a00d8, 0x11}, {0xc000160000, 0xcd2, 0xcd2}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc0004ffe48?}, {{0x853440, 0xc000474fa0}, {0xc0003a00d8, 0x11}, {0xc000160000, 0xcd2, 0xcd2}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0003a00d8, 0x11}, {0xc0000244b0, 0x14}, {0xc000160000, 0xcd2, 0xcd2})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0000244b0, 0x14}, {0xc00039bb00, 0xd19, 0xd19})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x88, {0xc00039bb00, 0xd19, 0xd19})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 61865
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62587 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc000374300, 0xc00030a3e0)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc00030a3e0?}, {0x8c7ffe, 0x4}, {0xc000289ad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0x122?}, {0xc000289ad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0000244a2, 0x7}, {{0x853440, 0xc0003b69e0}, {0xc000024498, 0x11}, {0xc0000e1180, 0x122, 0x122}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc000289e48?}, {{0x853440, 0xc0003b69e0}, {0xc000024498, 0x11}, {0xc0000e1180, 0x122, 0x122}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc000024498, 0x11}, {0xc0002ca060, 0x14}, {0xc0000e1180, 0x122, 0x122})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc000224a80, 0x169, 0x169})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x6c, {0xc000224a80, 0x169, 0x169})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62460 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc0008db100, 0xc0004a33a0)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc0004a33a0?}, {0x8c7ffe, 0x4}, {0xc0001cdad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0x138?}, {0xc0001cdad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc000024262, 0x7}, {{0x853440, 0xc00041f1e0}, {0xc000024258, 0x11}, {0xc000254a00, 0x138, 0x138}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc0001cde48?}, {{0x853440, 0xc00041f1e0}, {0xc000024258, 0x11}, {0xc000254a00, 0x138, 0x138}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc000024258, 0x11}, {0xc0002ca060, 0x14}, {0xc000254a00, 0x138, 0x138})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc000290780, 0x17f, 0x17f})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x47, {0xc000290780, 0x17f, 0x17f})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62589 [runnable]:
6.5840/tester1/demux.(*DemuxClnt).SendReceive(0xc0000d0be0, {0xc000488200, 0xf7, 0x100})
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:99 +0x168
6.5840/tester1/sockrpc.(*RPCClnt).RPC(0xc0002a4990, {0xc0003a0288, 0x12}, {0xc000334300, 0xb1, 0xb1})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcclnt.go:39 +0x131
6.5840/tester1.(*DaemonClnt).forward(...)
        /home/zxc/6.5840/src/tester1/daemonclnt.go:116
6.5840/labrpc.(*Server).dispatch(0xc00034f400, {0x8f5e98?, 0x899380?}, {{0x853440, 0xc0003b6360}, {0xc0003a0288, 0x12}, {0xc000334300, 0xb1, 0xb1}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:527 +0x355
6.5840/labrpc.(*Network).processReq.func1()
        /home/zxc/6.5840/src/labrpc/labrpc.go:314 +0xc7
created by 6.5840/labrpc.(*Network).processReq in goroutine 62567
        /home/zxc/6.5840/src/labrpc/labrpc.go:313 +0x315

goroutine 62347 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc0001ff500, 0xc0001f35c0)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc0001f35c0?}, {0x8c7ffe, 0x4}, {0xc0001b9ad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0x14d?}, {0xc0001b9ad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0001c854a, 0x7}, {{0x853440, 0xc0004ec820}, {0xc0001c8540, 0x11}, {0xc0000a29a0, 0x14d, 0x14d}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc0001b9e48?}, {{0x853440, 0xc0004ec820}, {0xc0001c8540, 0x11}, {0xc0000a29a0, 0x14d, 0x14d}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0001c8540, 0x11}, {0xc0002ca060, 0x14}, {0xc0000a29a0, 0x14d, 0x14d})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc000212340, 0x194, 0x194})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x2b, {0xc000212340, 0x194, 0x194})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62586 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc0001fe580, 0xc0004a3b00)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc0004a3b00?}, {0x8c7ffe, 0x4}, {0xc000369ad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0x122?}, {0xc000369ad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0003a021a, 0x7}, {{0x853440, 0xc00041fd30}, {0xc0003a0210, 0x11}, {0xc00028c780, 0x122, 0x122}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc000369e48?}, {{0x853440, 0xc00041fd30}, {0xc0003a0210, 0x11}, {0xc00028c780, 0x122, 0x122}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0003a0210, 0x11}, {0xc0002ca060, 0x14}, {0xc00028c780, 0x122, 0x122})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc000224780, 0x169, 0x169})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x6b, {0xc000224780, 0x169, 0x169})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62285 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc000aefa00, 0xc0002de3c0)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc0002de3c0?}, {0x8c7ffe, 0x4}, {0xc00026bad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0xcd2?}, {0xc00026bad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0003a021a, 0x7}, {{0x853440, 0xc0004ec650}, {0xc0003a0210, 0x11}, {0xc000164380, 0xcd2, 0xcd2}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc00026be48?}, {{0x853440, 0xc0004ec650}, {0xc0003a0210, 0x11}, {0xc000164380, 0xcd2, 0xcd2}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0003a0210, 0x11}, {0xc0000244b0, 0x14}, {0xc000164380, 0xcd2, 0xcd2})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0000244b0, 0x14}, {0xc0001e3b00, 0xd19, 0xd19})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x8c, {0xc0001e3b00, 0xd19, 0xd19})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 61865
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 61944 [IO wait]:
internal/poll.runtime_pollWait(0x72d3fc386400, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0001ec420, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Read(0xc0001ec400, {0xc0005c4000, 0x10000, 0x10000})
        /usr/local/go/src/internal/poll/fd_unix.go:165 +0x499
net.(*netFD).Read(0xc0001ec400, {0xc0005c4000, 0x10000, 0x10000})
        /usr/local/go/src/net/fd_posix.go:68 +0x4b
net.(*conn).Read(0xc000d5c250, {0xc0005c4000, 0x10000, 0x10000})
        /usr/local/go/src/net/net.go:196 +0xad
bufio.(*Reader).Read(0xc0002d83c0, {0xc0002f229c, 0x4, 0x4})
        /usr/local/go/src/bufio/bufio.go:245 +0x4b8
io.ReadAtLeast({0x8ebc60, 0xc0002d83c0}, {0xc0002f229c, 0x4, 0x4}, 0x4)
        /usr/local/go/src/io/io.go:335 +0xd1
io.ReadFull(...)
        /usr/local/go/src/io/io.go:354
encoding/binary.Read({0x8ebc60, 0xc0002d83c0}, {0x8f2c70, 0xbbf3c0}, {0x846200, 0xc000325ec8})
        /usr/local/go/src/encoding/binary/binary.go:262 +0xb7
6.5840/tester1/demux.(*transport).ReadCall(0xc0002a49f0)
        /home/zxc/6.5840/src/tester1/demux/transport.go:50 +0x85
6.5840/tester1/demux.(*DemuxClnt).reader(0xc000b440a0)
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:68 +0x68
created by 6.5840/tester1/demux.NewDemuxClnt in goroutine 59844
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:45 +0x365

goroutine 62293 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc000578300, 0xc000076a00)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc000076a00?}, {0x8c7ffe, 0x4}, {0xc000431ad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0x14d?}, {0xc000431ad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0002ca00a, 0x7}, {{0x853440, 0xc000376560}, {0xc0002ca000, 0x11}, {0xc000330000, 0x14d, 0x14d}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc000431e48?}, {{0x853440, 0xc000376560}, {0xc0002ca000, 0x11}, {0xc000330000, 0x14d, 0x14d}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0002ca000, 0x11}, {0xc0002ca060, 0x14}, {0xc000330000, 0x14d, 0x14d})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc00031a340, 0x194, 0x194})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x2d, {0xc00031a340, 0x194, 0x194})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62567 [select]:
6.5840/labrpc.(*Network).processReq(0xc000696550, {{0x853440, 0xc0003b6360}, {0xc0003a0288, 0x12}, {0xc000334300, 0xb1, 0xb1}, 0xc0007fc4d0})
        /home/zxc/6.5840/src/labrpc/labrpc.go:325 +0x59a
created by 6.5840/labrpc.MakeNetwork.func1 in goroutine 59845
        /home/zxc/6.5840/src/labrpc/labrpc.go:215 +0x7b

goroutine 59845 [select]:
6.5840/labrpc.MakeNetwork.func1()
        /home/zxc/6.5840/src/labrpc/labrpc.go:211 +0x153
created by 6.5840/labrpc.MakeNetwork in goroutine 59844
        /home/zxc/6.5840/src/labrpc/labrpc.go:209 +0x2bf

goroutine 62256 [runnable]:
syscall.Syscall(0x0, 0x10, 0xc0005e4000, 0x10000)
        /usr/local/go/src/syscall/syscall_linux.go:74 +0x2b
syscall.read(0x10, {0xc0005e4000, 0x10000, 0x800000?})
        /usr/local/go/src/syscall/zsyscall_linux_amd64.go:736 +0x57
syscall.Read(0x10, {0xc0005e4000, 0x10000, 0x10000})
        /usr/local/go/src/syscall/syscall_unix.go:183 +0x49
internal/poll.ignoringEINTRIO(...)
        /usr/local/go/src/internal/poll/fd_unix.go:738
internal/poll.(*FD).Read(0xc0004ee400, {0xc0005e4000, 0x10000, 0x10000})
        /usr/local/go/src/internal/poll/fd_unix.go:161 +0x3af
net.(*netFD).Read(0xc0004ee400, {0xc0005e4000, 0x10000, 0x10000})
        /usr/local/go/src/net/fd_posix.go:68 +0x4b
net.(*conn).Read(0xc000d5d498, {0xc0005e4000, 0x10000, 0x10000})
        /usr/local/go/src/net/net.go:196 +0xad
bufio.(*Reader).Read(0xc000118c00, {0xc0004380ec, 0x4, 0x4})
        /usr/local/go/src/bufio/bufio.go:245 +0x4b8
io.ReadAtLeast({0x8ebc60, 0xc000118c00}, {0xc0004380ec, 0x4, 0x4}, 0x4)
        /usr/local/go/src/io/io.go:335 +0xd1
io.ReadFull(...)
        /usr/local/go/src/io/io.go:354
encoding/binary.Read({0x8ebc60, 0xc000118c00}, {0x8f2c70, 0xbbf3c0}, {0x846200, 0xc00047dec8})
        /usr/local/go/src/encoding/binary/binary.go:262 +0xb7
6.5840/tester1/demux.(*transport).ReadCall(0xc0002a4840)
        /home/zxc/6.5840/src/tester1/demux/transport.go:50 +0x85
6.5840/tester1/demux.(*DemuxClnt).reader(0xc0000d0be0)
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:68 +0x68
created by 6.5840/tester1/demux.NewDemuxClnt in goroutine 59844
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:45 +0x365

goroutine 59846 [IO wait]:
internal/poll.runtime_pollWait(0x72d404460000, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0004ee5a0, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Accept(0xc0004ee580)
        /usr/local/go/src/internal/poll/fd_unix.go:613 +0x4ea
net.(*netFD).accept(0xc0004ee580)
        /usr/local/go/src/net/fd_unix.go:150 +0x45
net.(*UnixListener).accept(0xc000617b60)
        /usr/local/go/src/net/unixsock_posix.go:172 +0x3e
net.(*UnixListener).Accept(0xc000617b60)
        /usr/local/go/src/net/unixsock.go:267 +0x65
6.5840/tester1/sockrpc.(*RPCSrv).listen(0xc000617530)
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:48 +0x1c8
created by 6.5840/tester1/sockrpc.NewRPCSrv in goroutine 59844
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:24 +0x1ff

goroutine 62004 [IO wait]:
internal/poll.runtime_pollWait(0x72d40447c000, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0004ee1a0, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Read(0xc0004ee180, {0xc000524000, 0x10000, 0x10000})
        /usr/local/go/src/internal/poll/fd_unix.go:165 +0x499
net.(*netFD).Read(0xc0004ee180, {0xc000524000, 0x10000, 0x10000})
        /usr/local/go/src/net/fd_posix.go:68 +0x4b
net.(*conn).Read(0xc000006490, {0xc000524000, 0x10000, 0x10000})
        /usr/local/go/src/net/net.go:196 +0xad
bufio.(*Reader).Read(0xc000118240, {0xc0002f3f3c, 0x4, 0x4})
        /usr/local/go/src/bufio/bufio.go:245 +0x4b8
io.ReadAtLeast({0x8ebc60, 0xc000118240}, {0xc0002f3f3c, 0x4, 0x4}, 0x4)
        /usr/local/go/src/io/io.go:335 +0xd1
io.ReadFull(...)
        /usr/local/go/src/io/io.go:354
encoding/binary.Read({0x8ebc60, 0xc000118240}, {0x8f2c70, 0xbbf3c0}, {0x846200, 0xc0001d1e60})
        /usr/local/go/src/encoding/binary/binary.go:262 +0xb7
6.5840/tester1/demux.(*transport).ReadCall(0xc000280c60)
        /home/zxc/6.5840/src/tester1/demux/transport.go:50 +0x85
6.5840/tester1/demux.(*DemuxSrv).reader(0xc0000d0870)
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:51 +0x63
created by 6.5840/tester1/demux.NewDemuxSrv in goroutine 59846
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:33 +0x369

goroutine 62446 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc0002e2f40, 0xc0002dfd60)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc0002dfd60?}, {0x8c7ffe, 0x4}, {0xc0004fbad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0x138?}, {0xc0004fbad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0001c8172, 0x7}, {{0x853440, 0xc00046bca0}, {0xc0001c8168, 0x11}, {0xc00033c640, 0x138, 0x138}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc0004fbe48?}, {{0x853440, 0xc00046bca0}, {0xc0001c8168, 0x11}, {0xc00033c640, 0x138, 0x138}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0001c8168, 0x11}, {0xc0002ca060, 0x14}, {0xc00033c640, 0x138, 0x138})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc0000e0900, 0x17f, 0x17f})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x49, {0xc0000e0900, 0x17f, 0x17f})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62516 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc00032b740, 0xc00034fac0)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc00034fac0?}, {0x8c7ffe, 0x4}, {0xc0001c7ad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0xd71?}, {0xc0001c7ad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0001c82aa, 0x7}, {{0x853440, 0xc000475cc0}, {0xc0001c82a0, 0x11}, {0xc000165100, 0xd71, 0xd71}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc0001c7e48?}, {{0x853440, 0xc000475cc0}, {0xc0001c82a0, 0x11}, {0xc000165100, 0xd71, 0xd71}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0001c82a0, 0x11}, {0xc0002ca060, 0x14}, {0xc000165100, 0xd71, 0xd71})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc0001e3000, 0xdb8, 0xdb8})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x51, {0xc0001e3000, 0xdb8, 0xdb8})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 61943 [IO wait]:
internal/poll.runtime_pollWait(0x72d404283800, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0001ec120, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Read(0xc0001ec100, {0xc000554000, 0x10000, 0x10000})
        /usr/local/go/src/internal/poll/fd_unix.go:165 +0x499
net.(*netFD).Read(0xc0001ec100, {0xc000554000, 0x10000, 0x10000})
        /usr/local/go/src/net/fd_posix.go:68 +0x4b
net.(*conn).Read(0xc000d5c018, {0xc000554000, 0x10000, 0x10000})
        /usr/local/go/src/net/net.go:196 +0xad
bufio.(*Reader).Read(0xc0002d8180, {0xc000113c8c, 0x4, 0x4})
        /usr/local/go/src/bufio/bufio.go:245 +0x4b8
io.ReadAtLeast({0x8ebc60, 0xc0002d8180}, {0xc000113c8c, 0x4, 0x4}, 0x4)
        /usr/local/go/src/io/io.go:335 +0xd1
io.ReadFull(...)
        /usr/local/go/src/io/io.go:354
encoding/binary.Read({0x8ebc60, 0xc0002d8180}, {0x8f2c70, 0xbbf3c0}, {0x846200, 0xc0000cfec8})
        /usr/local/go/src/encoding/binary/binary.go:262 +0xb7
6.5840/tester1/demux.(*transport).ReadCall(0xc0002a40f0)
        /home/zxc/6.5840/src/tester1/demux/transport.go:50 +0x85
6.5840/tester1/demux.(*DemuxClnt).reader(0xc000b44000)
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:68 +0x68
created by 6.5840/tester1/demux.NewDemuxClnt in goroutine 59844
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:45 +0x365

goroutine 62472 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc000578b40, 0xc00032cf00)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc00032cf00?}, {0x8c7ffe, 0x4}, {0xc000177ad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0xd71?}, {0xc000177ad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0003a009a, 0x7}, {{0x853440, 0xc000377010}, {0xc0003a0090, 0x11}, {0xc000274000, 0xd71, 0xd71}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc000177e48?}, {{0x853440, 0xc000377010}, {0xc0003a0090, 0x11}, {0xc000274000, 0xd71, 0xd71}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0003a0090, 0x11}, {0xc0002ca060, 0x14}, {0xc000274000, 0xd71, 0xd71})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc000434000, 0xdb8, 0xdb8})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x5f, {0xc000434000, 0xdb8, 0xdb8})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62475 [IO wait]:
internal/poll.runtime_pollWait(0x72d404284600, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0004ee020, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Read(0xc0004ee000, {0xc000504000, 0x10000, 0x10000})
        /usr/local/go/src/internal/poll/fd_unix.go:165 +0x499
net.(*netFD).Read(0xc0004ee000, {0xc000504000, 0x10000, 0x10000})
        /usr/local/go/src/net/fd_posix.go:68 +0x4b
net.(*conn).Read(0xc0004b4b50, {0xc000504000, 0x10000, 0x10000})
        /usr/local/go/src/net/net.go:196 +0xad
bufio.(*Reader).Read(0xc0001183c0, {0xc000019f3c, 0x4, 0x4})
        /usr/local/go/src/bufio/bufio.go:245 +0x4b8
io.ReadAtLeast({0x8ebc60, 0xc0001183c0}, {0xc000019f3c, 0x4, 0x4}, 0x4)
        /usr/local/go/src/io/io.go:335 +0xd1
io.ReadFull(...)
        /usr/local/go/src/io/io.go:354
encoding/binary.Read({0x8ebc60, 0xc0001183c0}, {0x8f2c70, 0xbbf3c0}, {0x846200, 0xc00046fec8})
        /usr/local/go/src/encoding/binary/binary.go:262 +0xb7
6.5840/tester1/demux.(*transport).ReadCall(0xc000416330)
        /home/zxc/6.5840/src/tester1/demux/transport.go:50 +0x85
6.5840/tester1/demux.(*DemuxClnt).reader(0xc0000d0960)
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:68 +0x68
created by 6.5840/tester1/demux.NewDemuxClnt in goroutine 59844
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:45 +0x365

goroutine 62255 [IO wait]:
internal/poll.runtime_pollWait(0x72d3fc386000, 0x72)
        /usr/local/go/src/runtime/netpoll.go:351 +0x85
internal/poll.(*pollDesc).wait(0xc0004ee0a0, 0x72, 0x0)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:84 +0xb1
internal/poll.(*pollDesc).waitRead(...)
        /usr/local/go/src/internal/poll/fd_poll_runtime.go:89
internal/poll.(*FD).Read(0xc0004ee080, {0xc000594000, 0x10000, 0x10000})
        /usr/local/go/src/internal/poll/fd_unix.go:165 +0x499
net.(*netFD).Read(0xc0004ee080, {0xc000594000, 0x10000, 0x10000})
        /usr/local/go/src/net/fd_posix.go:68 +0x4b
net.(*conn).Read(0xc000d5d260, {0xc000594000, 0x10000, 0x10000})
        /usr/local/go/src/net/net.go:196 +0xad
bufio.(*Reader).Read(0xc000118960, {0xc000113a2c, 0x4, 0x4})
        /usr/local/go/src/bufio/bufio.go:245 +0x4b8
io.ReadAtLeast({0x8ebc60, 0xc000118960}, {0xc000113a2c, 0x4, 0x4}, 0x4)
        /usr/local/go/src/io/io.go:335 +0xd1
io.ReadFull(...)
        /usr/local/go/src/io/io.go:354
encoding/binary.Read({0x8ebc60, 0xc000118960}, {0x8f2c70, 0xbbf3c0}, {0x846200, 0xc0003d9ec8})
        /usr/local/go/src/encoding/binary/binary.go:262 +0xb7
6.5840/tester1/demux.(*transport).ReadCall(0xc000417da0)
        /home/zxc/6.5840/src/tester1/demux/transport.go:50 +0x85
6.5840/tester1/demux.(*DemuxClnt).reader(0xc0000d0af0)
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:68 +0x68
created by 6.5840/tester1/demux.NewDemuxClnt in goroutine 59844
        /home/zxc/6.5840/src/tester1/demux/dmxclnt.go:45 +0x365

goroutine 62360 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc0000fec00, 0xc0002df9c0)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc0002df9c0?}, {0x8c7ffe, 0x4}, {0xc00026fad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0x138?}, {0xc00026fad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc00002430a, 0x7}, {{0x853440, 0xc000475a30}, {0xc000024300, 0x11}, {0xc0001f8000, 0x138, 0x138}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc00026fe48?}, {{0x853440, 0xc000475a30}, {0xc000024300, 0x11}, {0xc0001f8000, 0x138, 0x138}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc000024300, 0x11}, {0xc0002ca060, 0x14}, {0xc0001f8000, 0x138, 0x138})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc0001ea180, 0x17f, 0x17f})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x24, {0xc0001ea180, 0x17f, 0x17f})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 62506 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc00021a3c0, 0xc000612540)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc000612540?}, {0x8c7ffe, 0x4}, {0xc0002ebad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0xd71?}, {0xc0002ebad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0001c830a, 0x7}, {{0x853440, 0xc0001ee670}, {0xc0001c8300, 0x11}, {0xc000275b00, 0xd71, 0xd71}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc0002ebe48?}, {{0x853440, 0xc0001ee670}, {0xc0001c8300, 0x11}, {0xc000275b00, 0xd71, 0xd71}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0001c8300, 0x11}, {0xc0002ca060, 0x14}, {0xc000275b00, 0xd71, 0xd71})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0002ca060, 0x14}, {0xc00020c000, 0xdb8, 0xdb8})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x54, {0xc00020c000, 0xdb8, 0xdb8})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 62004
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a

goroutine 59844 [sleep]:
time.Sleep(0x1fd43180)
        /usr/local/go/src/runtime/time.go:363 +0x165
6.5840/raft1.(*Test).checkOneLeader(0xc0002d8ba0)
        /home/zxc/6.5840/src/raft1/test.go:118 +0xa5
6.5840/raft1.snapcommon(0xc00001cfc8, {0x8d4f5e, 0x24}, 0x0, 0x0, 0x1)
        /home/zxc/6.5840/src/raft1/raft_test.go:1263 +0x7dd
6.5840/raft1.TestSnapshotInstallUnCrash3D(0xc00001cfc8)
        /home/zxc/6.5840/src/raft1/raft_test.go:1286 +0x3d
testing.tRunner(0xc00001cfc8, 0x8e6998)
        /usr/local/go/src/testing/testing.go:2036 +0x21d
created by testing.(*T).Run in goroutine 1
        /usr/local/go/src/testing/testing.go:2101 +0xb13

goroutine 62226 [chan receive]:
6.5840/labrpc.(*ClientEnd).Forward(...)
        /home/zxc/6.5840/src/labrpc/labrpc.go:179
6.5840/tester1.(*TesterRPC).Forward(0xc000029040, 0xc000375440, 0xc0002df4a0)
        /home/zxc/6.5840/src/tester1/testsrv.go:46 +0x30b
reflect.Value.call({0xc0000d0500?, 0xc000389520?, 0xc0002df4a0?}, {0x8c7ffe, 0x4}, {0xc00002dad0, 0x3, 0x88bf60?})
        /usr/local/go/src/reflect/value.go:586 +0x1225
reflect.Value.Call({0xc0000d0500?, 0xc000389520?, 0x139?}, {0xc00002dad0, 0x3, 0x3})
        /usr/local/go/src/reflect/value.go:369 +0xb6
6.5840/labrpc.(*Service).dispatch(0xc0002142c0, {0xc0002ca472, 0x7}, {{0x853440, 0xc0004ed6f0}, {0xc0002ca468, 0x11}, {0xc00030f7c0, 0x139, 0x139}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:603 +0x40c
6.5840/labrpc.(*Server).dispatch(0xc000612140, {0x4d37c9?, 0xc00002de48?}, {{0x853440, 0xc0004ed6f0}, {0xc0002ca468, 0x11}, {0xc00030f7c0, 0x139, 0x139}, ...})
        /home/zxc/6.5840/src/labrpc/labrpc.go:532 +0x274
6.5840/labrpc.(*Server).Dispatch(0xc000612140, {0xc000243540, 0x14}, {0xc0002ca468, 0x11}, {0xc0000244b0, 0x14}, {0xc00030f7c0, 0x139, 0x139})
        /home/zxc/6.5840/src/labrpc/labrpc.go:509 +0x150
6.5840/tester1/sockrpc.(*RPCSrv).ServeRequest(0xc000617530, {0xc0000244b0, 0x14}, {0xc000159680, 0x180, 0x180})
        /home/zxc/6.5840/src/tester1/sockrpc/rpcsrv.go:62 +0x1a5
6.5840/tester1/demux.(*DemuxSrv).reader.func1(0x71, {0xc000159680, 0x180, 0x180})
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:61 +0xb7
created by 6.5840/tester1/demux.(*DemuxSrv).reader in goroutine 61865
        /home/zxc/6.5840/src/tester1/demux/dmxsrv.go:60 +0x3a
exit status 2
FAIL    6.5840/raft1    600.033s
make: *** [Makefile:23: raft1] Error 1
```

统一最后 rf.persist() 保存 persistent state  

severTask 应用 log 从超时触发，改为用信号量 sync.Cond 唤醒触发  

快速复制：Start 后立即触发同步  
	目前新指令进来后，要等 leaderTask 下一次 100~150ms 的轮询  
	优化：在 Start 函数返回前，异步启动一个复制任务  

幽灵选票（Ghost Votes）  
	在 `ticker` 发起选举时，异步发送了 `RequestVote` RPC。因为网络可能会有延迟，当已经因为超时进入了下一个 Term（或者变成了 Follower），旧的 RPC 回复才姗姗来迟，在 `ticker()` 内部的匿名协程中判定 RPC 返回时是否还是当前 Term  

测试通过，不再超时  

```go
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
								// DPrintf("%v server %d nextIndex %d", reply.Success, target, rf.nextIndex[target])
								return
							}
						}
					}(idx)
				}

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

```bash
$ make raft1
go build -race -o main/raft1d main/raft1d.go
cd raft1 && go test -v -race
=== RUN   TestInitialElection3A
Test (3A): initial election (reliable network)...
  ... Passed --  time  3.0s #peers 3 #RPCs    46 #Ops    0
--- PASS: TestInitialElection3A (3.36s)
=== RUN   TestReElection3A
Test (3A): election after network failure (reliable network)...
  ... Passed --  time  4.9s #peers 3 #RPCs   106 #Ops    0
--- PASS: TestReElection3A (5.23s)
=== RUN   TestManyElections3A
Test (3A): multiple elections (reliable network)...
  ... Passed --  time  5.5s #peers 7 #RPCs   438 #Ops    0
--- PASS: TestManyElections3A (6.24s)
=== RUN   TestBasicAgree3B
Test (3B): basic agreement (reliable network)...
  ... Passed --  time  0.9s #peers 3 #RPCs    20 #Ops    3
--- PASS: TestBasicAgree3B (1.26s)
=== RUN   TestRPCBytes3B
Test (3B): RPC byte count (reliable network)...
  ... Passed --  time  3.2s #peers 3 #RPCs    70 #Ops   11
--- PASS: TestRPCBytes3B (3.51s)
=== RUN   TestFollowerFailure3B
Test (3B): test progressive failure of followers (reliable network)...
  ... Passed --  time  4.8s #peers 3 #RPCs   104 #Ops    3
--- PASS: TestFollowerFailure3B (5.10s)
=== RUN   TestLeaderFailure3B
Test (3B): test failure of leaders (reliable network)...
  ... Passed --  time  5.5s #peers 3 #RPCs   164 #Ops    3
--- PASS: TestLeaderFailure3B (5.84s)
=== RUN   TestFailAgree3B
Test (3B): agreement after follower reconnects (reliable network)...
  ... Passed --  time  6.3s #peers 3 #RPCs   122 #Ops    7
--- PASS: TestFailAgree3B (6.66s)
=== RUN   TestFailNoAgree3B
Test (3B): no agreement if too many followers disconnect (reliable network)...
  ... Passed --  time  3.5s #peers 5 #RPCs   180 #Ops    2
--- PASS: TestFailNoAgree3B (4.07s)
=== RUN   TestConcurrentStarts3B
Test (3B): concurrent Start()s (reliable network)...
  ... Passed --  time  0.7s #peers 3 #RPCs    20 #Ops    0
--- PASS: TestConcurrentStarts3B (1.01s)
=== RUN   TestRejoin3B
Test (3B): rejoin of partitioned leader (reliable network)...
  ... Passed --  time  5.0s #peers 3 #RPCs   134 #Ops    4
--- PASS: TestRejoin3B (5.30s)
=== RUN   TestBackup3B
Test (3B): leader backs up quickly over incorrect follower logs (reliable network)...
  ... Passed --  time 32.0s #peers 5 #RPCs  2996 #Ops  102
--- PASS: TestBackup3B (32.53s)
=== RUN   TestCount3B
Test (3B): RPC counts aren't too high (reliable network)...
  ... Passed --  time  2.4s #peers 3 #RPCs    60 #Ops    0
--- PASS: TestCount3B (2.70s)
=== RUN   TestPersist13C
Test (3C): basic persistence (reliable network)...
  ... Passed --  time  5.1s #peers 3 #RPCs    80 #Ops    6
--- PASS: TestPersist13C (5.40s)
=== RUN   TestPersist23C
Test (3C): more persistence (reliable network)...
  ... Passed --  time 17.4s #peers 5 #RPCs   424 #Ops   16
--- PASS: TestPersist23C (17.95s)
=== RUN   TestPersist33C
Test (3C): partitioned leader and one follower crash, leader restarts (reliable network)...
  ... Passed --  time  2.6s #peers 3 #RPCs    42 #Ops    4
--- PASS: TestPersist33C (2.90s)
=== RUN   TestFigure83C
Test (3C): Figure 8 (reliable network)...
  ... Passed --  time 42.0s #peers 5 #RPCs   884 #Ops    2
--- PASS: TestFigure83C (42.58s)
=== RUN   TestUnreliableAgree3C
Test (3C): unreliable agreement (unreliable network)...
  ... Passed --  time  6.6s #peers 5 #RPCs  1196 #Ops  246
--- PASS: TestUnreliableAgree3C (7.16s)
=== RUN   TestFigure8Unreliable3C
Test (3C): Figure 8 (unreliable) (unreliable network)...
  ... Passed --  time 43.6s #peers 5 #RPCs 10000 #Ops    2
--- PASS: TestFigure8Unreliable3C (44.23s)
=== RUN   TestReliableChurn3C
Test (3C): churn (reliable network)...
  ... Passed --  time 16.6s #peers 5 #RPCs  1920 #Ops    1
--- PASS: TestReliableChurn3C (17.25s)
=== RUN   TestUnreliableChurn3C
Test (3C): unreliable churn (unreliable network)...
  ... Passed --  time 16.8s #peers 5 #RPCs  1804 #Ops    1
--- PASS: TestUnreliableChurn3C (17.35s)
=== RUN   TestSnapshotBasic3D
Test (3D): snapshots basic (reliable network)...
  ... Passed --  time  8.5s #peers 3 #RPCs   618 #Ops   31
--- PASS: TestSnapshotBasic3D (8.87s)
=== RUN   TestSnapshotInstall3D
Test (3D): install snapshots (disconnect) (reliable network)...
  ... Passed --  time 62.4s #peers 3 #RPCs  1772 #Ops   91
--- PASS: TestSnapshotInstall3D (62.73s)
=== RUN   TestSnapshotInstallUnreliable3D
Test (3D): install snapshots (disconnect) (unreliable network)...
  ... Passed --  time 75.4s #peers 3 #RPCs  2036 #Ops   91
--- PASS: TestSnapshotInstallUnreliable3D (75.73s)
=== RUN   TestSnapshotInstallCrash3D
Test (3D): install snapshots (crash) (reliable network)...
  ... Passed --  time 46.7s #peers 3 #RPCs  1376 #Ops   91
--- PASS: TestSnapshotInstallCrash3D (47.02s)
=== RUN   TestSnapshotInstallUnCrash3D
Test (3D): install snapshots (crash) (unreliable network)...
  ... Passed --  time 52.6s #peers 3 #RPCs  1440 #Ops   91
--- PASS: TestSnapshotInstallUnCrash3D (52.97s)
=== RUN   TestSnapshotAllCrash3D
Test (3D): crash and restart all servers (unreliable network)...
  ... Passed --  time 20.0s #peers 3 #RPCs   396 #Ops   60
--- PASS: TestSnapshotAllCrash3D (20.31s)
=== RUN   TestSnapshotInit3D
Test (3D): snapshot initialization after crash (unreliable network)...
  ... Passed --  time  5.3s #peers 3 #RPCs    94 #Ops   14
--- PASS: TestSnapshotInit3D (5.68s)
PASS
ok      6.5840/raft1    511.987s
```

