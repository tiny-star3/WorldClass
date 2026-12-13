package mr

//
// RPC definitions.
//
// remember to capitalize all names.
//

//
// example to show how to declare the arguments
// and reply for an RPC.
//

type ExampleArgs struct {
	X int
}

type ExampleReply struct {
	Y int
}

// Add your RPC definitions here.
type WorkArgs struct {
	WorkId   int // -1表示请求任务，>=0表示第n-1个任务完成
	TaskType int // 0: Map, 1: Reduce
}

type WorkReply struct {
	WorkId   int    // 0表示Map，1表示Reduce, 2表示等待/请稍后再试，3表示所有任务结束
	Filename string // 任务Map时代表文件名
	NReduce  int    // 分成的 the number of reduce tasks
	TaskNum  int    // Map/Reduce task number
}
