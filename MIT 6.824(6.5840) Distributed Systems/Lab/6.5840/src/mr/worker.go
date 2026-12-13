package mr

import (
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"log"
	"net/rpc"
	"os"
	"regexp"
	"sort"
	"strconv"
	"time"
)

// Map functions return a slice of KeyValue.
type KeyValue struct {
	Key   string
	Value string
}

// for sorting by key.
type ByKey []KeyValue

// for sorting by key.
func (a ByKey) Len() int           { return len(a) }
func (a ByKey) Swap(i, j int)      { a[i], a[j] = a[j], a[i] }
func (a ByKey) Less(i, j int) bool { return a[i].Key < a[j].Key }

// use ihash(key) % NReduce to choose the reduce
// task number for each KeyValue emitted by Map.
func ihash(key string) int {
	h := fnv.New32a()
	h.Write([]byte(key))
	return int(h.Sum32() & 0x7fffffff)
}

var coordSockName string // socket for coordinator

// main/mrworker.go calls this function.
func Worker(sockname string, mapf func(string, string) []KeyValue,
	reducef func(string, []string) string) {

	coordSockName = sockname

	// Your worker implementation here.

	// uncomment to send the Example RPC to the coordinator.
	// CallExample()
	CallRequestWork(mapf, reducef)
}

func CallRequestWork(mapf func(string, string) []KeyValue, reducef func(string, []string) string) {
	for {
		args := WorkArgs{}
		args.WorkId = -1

		reply := WorkReply{}

		ok := call("Coordinator.RequestWork", &args, &reply)
		if ok {
			if reply.WorkId == 0 {
				filename := reply.Filename
				file, err := os.Open(filename)
				if err != nil {
					log.Fatalf("cannot open %v", filename)
				}
				content, err := io.ReadAll(file)
				if err != nil {
					log.Fatalf("cannot read %v", filename)
				}
				file.Close()
				kva := mapf(filename, string(content))
				buckets := [][]KeyValue{}
				for i := 0; i < reply.NReduce; i++ {
					buckets = append(buckets, []KeyValue{})
				}
				for _, kv := range kva {
					idx := ihash(kv.Key) % reply.NReduce
					buckets[idx] = append(buckets[idx], kv)
				}
				for index, bucket := range buckets {
					oname := "mr-" + strconv.Itoa(reply.TaskNum) + "-" + strconv.Itoa(index)
					tempFile, err := os.CreateTemp("", "mr-tmp-*")
					if err != nil {
						log.Fatal(err)
					}
					// 写入中间文件
					enc := json.NewEncoder(tempFile)
					for _, kv := range bucket {
						err := enc.Encode(&kv)
						if err != nil {
							log.Fatal(err)
						}
					}
					tempFile.Close()
					os.Rename(tempFile.Name(), oname)
				}
				// fmt.Println(reply.TaskNum, "Work Done")
				// 当前Map任务完成
				Doneargs := WorkArgs{}
				Doneargs.WorkId = reply.TaskNum
				Doneargs.TaskType = 0
				ok := call("Coordinator.RequestWork", &Doneargs, nil)
				if !ok {
					fmt.Printf("Done call failed!\n")
				}
			} else if reply.WorkId == 1 {
				pattern := fmt.Sprintf(`^mr.*%d$`, reply.TaskNum)
				reg := regexp.MustCompile(pattern)
				dir, _ := os.Open(".")
				files, _ := dir.Readdir(-1)
				intermediate := []KeyValue{}
				for _, f := range files {
					if !f.IsDir() && reg.MatchString(f.Name()) {
						file, err := os.Open(f.Name())
						if err != nil {
							log.Fatalf("cannot open %v", f.Name())
						}
						// 读取中间文件
						dec := json.NewDecoder(file)
						for {
							var kv KeyValue
							if err := dec.Decode(&kv); err != nil {
								break
							}
							intermediate = append(intermediate, kv)
						}
						file.Close()
					}
				}
				sort.Sort(ByKey(intermediate))
				oname := "mr-out-" + strconv.Itoa(reply.TaskNum)
				tempFile, err := os.CreateTemp("", "mr-tmp-*")
				if err != nil {
					log.Fatal(err)
				}
				i := 0
				for i < len(intermediate) {
					j := i + 1
					for j < len(intermediate) && intermediate[j].Key == intermediate[i].Key {
						j++
					}
					values := []string{}
					for k := i; k < j; k++ {
						values = append(values, intermediate[k].Value)
					}
					output := reducef(intermediate[i].Key, values)
					fmt.Fprintf(tempFile, "%v %v\n", intermediate[i].Key, output)
					i = j
				}
				tempFile.Close()
				os.Rename(tempFile.Name(), oname)
				// 当前Reduce任务完成
				Doneargs := WorkArgs{}
				Doneargs.WorkId = reply.TaskNum
				Doneargs.TaskType = 1
				ok := call("Coordinator.RequestWork", &Doneargs, nil)
				if !ok {
					fmt.Printf("Done call failed!\n")
				}
			} else if reply.WorkId == 2 {
				// 等待/请稍后再试
				time.Sleep(time.Second)
			} else if reply.WorkId == 3 {
				// 所有任务结束
				return
			}
		} else {
			fmt.Printf("Reuqest call failed!\n")
		}
	}

}

// example function to show how to make an RPC call to the coordinator.
//
// the RPC argument and reply types are defined in rpc.go.
func CallExample() {

	// declare an argument structure.
	args := ExampleArgs{}

	// fill in the argument(s).
	args.X = 99

	// declare a reply structure.
	reply := ExampleReply{}

	// send the RPC request, wait for the reply.
	// the "Coordinator.Example" tells the
	// receiving server that we'd like to call
	// the Example() method of struct Coordinator.
	ok := call("Coordinator.Example", &args, &reply)
	if ok {
		// reply.Y should be 100.
		fmt.Printf("reply.Y %v\n", reply.Y)
	} else {
		fmt.Printf("call failed!\n")
	}
}

// send an RPC request to the coordinator, wait for the response.
// usually returns true.
// returns false if something goes wrong.
func call(rpcname string, args interface{}, reply interface{}) bool {
	// c, err := rpc.DialHTTP("tcp", "127.0.0.1"+":1234")
	c, err := rpc.DialHTTP("unix", coordSockName)
	if err != nil {
		log.Fatal("dialing:", err)
	}
	defer c.Close()

	if err := c.Call(rpcname, args, reply); err == nil {
		return true
	}
	log.Printf("%d: call failed err %v", os.Getpid(), err)
	return false
}
