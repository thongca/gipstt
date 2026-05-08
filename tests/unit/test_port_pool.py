import pytest
import threading
import time
from gipstt.session.port_pool import PortPool


def test_allocate_single_port():
    """Allocate a single port from the pool"""
    pool = PortPool(start=40000, end=40010)
    port = pool.allocate()

    assert port is not None
    assert 40000 <= port < 40010
    assert port % 2 == 0  # RTP ports must be even


def test_allocate_returns_even_ports_only():
    """Allocated ports are always even (RTP requirement)"""
    pool = PortPool(start=40000, end=40010)

    allocated = []
    for _ in range(5):
        port = pool.allocate()
        if port is not None:
            allocated.append(port)

    for port in allocated:
        assert port % 2 == 0


def test_allocate_exhaustion():
    """Allocate returns None when pool is exhausted"""
    pool = PortPool(start=40000, end=40004)  # Only 2 even ports: 40000, 40002

    port1 = pool.allocate()
    port2 = pool.allocate()
    port3 = pool.allocate()  # Should be None

    assert port1 is not None
    assert port2 is not None
    assert port3 is None


def test_release_and_reallocate():
    """Released ports can be reallocated"""
    pool = PortPool(start=40000, end=40004)  # Only 2 even ports: 40000, 40002

    port1 = pool.allocate()
    port2 = pool.allocate()
    assert pool.allocate() is None  # Pool exhausted

    pool.release(port1)
    port3 = pool.allocate()

    assert port3 == port1  # Same port reallocated


def test_available_count():
    """available() returns correct count of free ports"""
    pool = PortPool(start=40000, end=40006)  # 3 even ports: 40000, 40002, 40004

    assert pool.available() == 3

    port1 = pool.allocate()
    assert pool.available() == 2

    port2 = pool.allocate()
    assert pool.available() == 1

    pool.release(port1)
    assert pool.available() == 2


def test_thread_safety_concurrent_allocations():
    """Multiple threads can safely allocate ports concurrently"""
    pool = PortPool(start=40000, end=40100)  # 50 even ports
    allocated_ports = []
    lock = threading.Lock()

    def allocate_ports():
        for _ in range(10):
            port = pool.allocate()
            if port is not None:
                with lock:
                    allocated_ports.append(port)
            time.sleep(0.001)  # Small delay to increase contention

    threads = [threading.Thread(target=allocate_ports) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # All allocated ports should be unique
    assert len(allocated_ports) == len(set(allocated_ports))
    # All ports should be even
    assert all(p % 2 == 0 for p in allocated_ports)


def test_thread_safety_concurrent_release():
    """Multiple threads can safely release ports concurrently"""
    pool = PortPool(start=40000, end=40020)  # 10 even ports

    # Allocate all ports
    ports = []
    for _ in range(10):
        port = pool.allocate()
        if port is not None:
            ports.append(port)

    assert pool.available() == 0

    # Release ports from multiple threads
    def release_ports(port_list):
        for port in port_list:
            pool.release(port)
            time.sleep(0.001)

    # Split ports among threads
    thread1_ports = ports[:5]
    thread2_ports = ports[5:]

    t1 = threading.Thread(target=release_ports, args=(thread1_ports,))
    t2 = threading.Thread(target=release_ports, args=(thread2_ports,))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert pool.available() == 10


def test_release_invalid_port():
    """Releasing a port not in the pool raises ValueError"""
    pool = PortPool(start=40000, end=40010)

    with pytest.raises(ValueError, match="not in pool range"):
        pool.release(50000)


def test_release_already_free_port():
    """Releasing an already free port raises ValueError"""
    pool = PortPool(start=40000, end=40010)

    port = pool.allocate()
    pool.release(port)

    with pytest.raises(ValueError, match="already free"):
        pool.release(port)


def test_invalid_range_start_greater_than_end():
    """Creating pool with start >= end raises ValueError"""
    with pytest.raises(ValueError, match="start must be less than end"):
        PortPool(start=40010, end=40000)


def test_invalid_range_odd_start():
    """Creating pool with odd start port raises ValueError"""
    with pytest.raises(ValueError, match="start port must be even"):
        PortPool(start=40001, end=40010)


def test_default_port_range():
    """PortPool uses default range 40000-41000 when not specified"""
    pool = PortPool()

    port = pool.allocate()
    assert port is not None
    assert 40000 <= port < 41000
    assert port % 2 == 0
