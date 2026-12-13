package mr

import (
	"log"
	"net"
	"net/http"
	"net/rpc"
	"os"
	"sync"
	"time"
)

type Coordinator struct {
	// Your definitions here.
	// Map任务
	Files            []string      // Map任务要处理的文件名
	MapTasks         int           // 已经分配出去的文件名数
	FinishedMapNum   int           // 已经完成的Map任务(文件名数)
	FinishedMapTasks map[int]bool  // 标记已完成的任务
	MapTime          map[int]int64 // 当前任务时间戳,超出10s视为崩溃，启动恢复

	// 控制变量
	Mu sync.Mutex

	// Reduce任务
	NReduce             int
	ReduceTasks         int           // 已经分配出去的Reduce任务
	FinishedReduceNum   int           // 已经完成的Reduce任务
	FinishedReduceTasks map[int]bool  // 标记已完成的任务
	ReduceTime          map[int]int64 // 当前任务时间戳,超出10s视为崩溃，启动恢复
}

// Your code here -- RPC handlers for the worker to call.

// an example RPC handler.
//
// the RPC argument and reply types are defined in rpc.go.
func (c *Coordinator) Example(args *ExampleArgs, reply *ExampleReply) error {
	reply.Y = args.X + 1
	return nil
}

func (c *Coordinator) RequestWork(args *WorkArgs, reply *WorkReply) error {
	c.Mu.Lock()
	defer c.Mu.Unlock()
	if args.WorkId == -1 {
		// 请求任务
		if c.FinishedMapNum < len(c.Files) && c.MapTasks < len(c.Files) {
			// 还有Map任务可分配
			reply.WorkId = 0
			reply.NReduce = c.NReduce
			reply.Filename = c.Files[c.MapTasks]
			reply.TaskNum = c.MapTasks
			c.MapTime[c.MapTasks] = time.Now().Unix()
			c.MapTasks++
		} else if c.FinishedMapNum < len(c.Files) && c.MapTasks == len(c.Files) {
			// Map任务都已经分配，但还未全部完成，等待
			// 查看是否有超时(10s)崩溃，有的话启动
			nowTime := time.Now().Unix()
			for i := 0; i < len(c.Files); i++ {
				if c.FinishedMapTasks[i] {
					continue
				}
				if nowTime-c.MapTime[i] > 10 {
					// 超时崩溃
					reply.WorkId = 0
					reply.NReduce = c.NReduce
					reply.Filename = c.Files[i]
					reply.TaskNum = i
					c.MapTime[i] = nowTime
					return nil
				}
			}
			reply.WorkId = 2
		} else if c.FinishedMapNum == len(c.Files) && c.ReduceTasks < c.NReduce {
			// Map任务都已经完成，分配Reduce任务
			reply.WorkId = 1
			reply.NReduce = c.NReduce
			reply.TaskNum = c.ReduceTasks
			c.ReduceTime[c.ReduceTasks] = time.Now().Unix()
			c.ReduceTasks++
		} else if c.FinishedMapNum == len(c.Files) && c.ReduceTasks == c.NReduce && c.FinishedReduceNum < c.NReduce {
			// Reduce任务都已经分配，但还未全部完成，等待
			// 查看是否有超时(10s)崩溃，有的话启动
			nowTime := time.Now().Unix()
			for i := 0; i < c.NReduce; i++ {
				if c.FinishedReduceTasks[i] {
					continue
				}
				if nowTime-c.ReduceTime[i] > 10 {
					// 超时崩溃
					reply.WorkId = 1
					reply.NReduce = c.NReduce
					reply.TaskNum = i
					c.ReduceTime[i] = nowTime
					return nil
				}
			}
			reply.WorkId = 2
		} else if c.FinishedReduceNum == c.NReduce {
			// 所有任务都已经完成
			reply.WorkId = 3
		}
	} else {
		// fmt.Println(args.WorkId, "Work Done2")
		// 任务完成
		if c.FinishedMapNum < len(c.Files) && args.TaskType == 0 {
			// Map任务完成
			if c.FinishedMapTasks[args.WorkId] == false {
				c.FinishedMapTasks[args.WorkId] = true
				c.FinishedMapNum++
			}
		} else if c.FinishedReduceNum < c.NReduce && args.TaskType == 1 {
			// Reduce任务完成
			if c.FinishedReduceTasks[args.WorkId] == false {
				c.FinishedReduceTasks[args.WorkId] = true
				c.FinishedReduceNum++
			}
			if c.FinishedReduceNum == c.NReduce {
				reply.WorkId = 3
			}
		}
	}
	return nil
}

// start a thread that listens for RPCs from worker.go
func (c *Coordinator) server(sockname string) {
	rpc.Register(c)
	rpc.HandleHTTP()
	os.Remove(sockname)
	l, e := net.Listen("unix", sockname)
	if e != nil {
		log.Fatalf("listen error %s: %v", sockname, e)
	}
	go http.Serve(l, nil)
}

// main/mrcoordinator.go calls Done() periodically to find out
// if the entire job has finished.
func (c *Coordinator) Done() bool {
	c.Mu.Lock()
	defer c.Mu.Unlock()
	return c.FinishedReduceNum == c.NReduce
}

// create a Coordinator.
// main/mrcoordinator.go calls this function.
// nReduce is the number of reduce tasks to use.
func MakeCoordinator(sockname string, files []string, nReduce int) *Coordinator {
	c := Coordinator{}

	// Your code here.
	c.Files = files
	c.MapTasks = 0
	c.FinishedMapNum = 0
	c.FinishedMapTasks = make(map[int]bool)
	c.FinishedReduceNum = 0
	c.FinishedReduceTasks = make(map[int]bool)
	c.ReduceTasks = 0
	c.MapTime = make(map[int]int64)
	c.ReduceTime = make(map[int]int64)
	c.NReduce = nReduce
	c.server(sockname)
	return &c
}
