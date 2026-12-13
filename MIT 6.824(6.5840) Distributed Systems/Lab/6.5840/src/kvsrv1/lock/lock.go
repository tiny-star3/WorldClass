package lock

import (
	"time"

	"6.5840/kvsrv1/rpc"
	kvtest "6.5840/kvtest1"
)

type Lock struct {
	// IKVClerk is a go interface for k/v clerks: the interface hides
	// the specific Clerk type of ck but promises that ck supports
	// Put and Get.  The tester passes the clerk in when calling
	// MakeLock().
	ck kvtest.IKVClerk
	// You may add code here
	lockname string
	value    string
}

// The tester calls MakeLock() and passes in a k/v clerk; your code can
// perform a Put or Get by calling lk.ck.Put() or lk.ck.Get().
//
// This interface supports multiple locks by means of the
// lockname argument; locks with different names should be
// independent.
func MakeLock(ck kvtest.IKVClerk, lockname string) *Lock {
	lk := &Lock{ck: ck}
	// You may add code here
	lk.lockname = lockname
	lk.value = kvtest.RandValue(8)
	for {
		_, _, err := lk.ck.Get(lk.lockname)
		// 当前锁未创建
		if err == rpc.ErrNoKey {
			err = lk.ck.Put(lockname, "", 0)
			if err == rpc.OK {
				break
			}
		} else {
			break
		}
	}
	return lk
}

func (lk *Lock) Acquire() {
	// Your code here
	for {
		value, version, err := lk.ck.Get(lk.lockname)
		// 如果因为某种原因（比如服务器重启、数据丢失或者 MakeLock 初始化还没完成）
		// 尝试新建一个锁
		if err == rpc.ErrNoKey {
			err = lk.ck.Put(lk.lockname, lk.value, 0)
			if err == rpc.OK {
				return
			}
		}
		// 如果已经有人持锁，查看是否是自己的，是自己的就退出，可能是重复发送，之前成功了
		// 每个客户端都要一份lk，里面的lk.value值不同
		if err == rpc.OK && value == lk.value {
			return
		}
		// 空字符串，当前无人持锁
		if len(value) == 0 {
			err = lk.ck.Put(lk.lockname, lk.value, version)
			if err == rpc.OK {
				return
			}
		}
		// 加入退避（Backoff）, 增加休眠，对网络更友好
		time.Sleep(100 * time.Millisecond)
	}
}

func (lk *Lock) Release() {
	// Your code here
	for {
		value, version, err := lk.ck.Get(lk.lockname)
		if err == rpc.ErrNoKey {
			return
		}
		// 如果已经锁已经释放，就退出，可能是重复发送，之前成功了
		if err == rpc.OK && len(value) == 0 {
			return
		}
		if value == lk.value {
			err = lk.ck.Put(lk.lockname, "", version)
			if err == rpc.OK {
				return
			}
		} else {
			// 未知故障
			return
		}
	}
}
