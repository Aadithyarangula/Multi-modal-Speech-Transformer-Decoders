import threading
import time

# Shared resource
counter = 0

# Lock for mutual exclusion
lock = threading.Lock()

def critical_section(thread_name):
    global counter
    
    print(f"{thread_name} is waiting to enter critical section")
    
    lock.acquire()   # Entry Section
    print(f"{thread_name} has entered critical section")
    
    temp = counter
    time.sleep(1)   # Simulate processing
    counter = temp + 1
    
    print(f"{thread_name} updated counter to {counter}")
    
    print(f"{thread_name} is leaving critical section")
    lock.release()   # Exit Section


# Creating threads
t1 = threading.Thread(target=critical_section, args=("Thread-1",))
t2 = threading.Thread(target=critical_section, args=("Thread-2",))

# Start execution
t1.start()
t2.start()

# Wait for completion
t1.join()
t2.join()

print("Final Counter Value:", counter)