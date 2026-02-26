from typing import List,Dict, Tuple
from memory_hierarchy import MemoryHierarchy
from stdp_controller import STDPController
from isa_design import SpikePacket

class CoherentRoutingLogic:
    """Coordinates spike event routing across memory tiers with STDP-aware decisions."""
    
    def __init__(self, hierarchy: MemoryHierarchy, stdp_controller: STDPController):
        self.hierarchy = hierarchy
        self.stdp_controller = stdp_controller
        self.burst_thresholds = {
            "tier0": 16,    # Max burst size for Tier-0
            "tier1": 128,   # Max burst size for Tier-1
            "tier2": None   # No explicit limit for Tier-2
        }
    
    def route_spikes(self, packets: List[SpikePacket]) -> Dict[str, List[SpikePacket]]:
        """
        Routes spike packets to optimal memory tier based on burst characteristics.
        
        Args:
            packets: Incoming spike packets to route
            
        Returns:
            Dict mapping tier names to routed packets
        """
        tier_assignments = {"tier0": [], "tier1": [], "tier2": []}
        
        for packet in packets:
            burst_size = len(packet.data)
            tier = self._select_tier(burst_size)
            
            if tier == "tier0":
                tier_assignments["tier0"].append(packet)
            elif tier == "tier1":
                tier_assignments["tier1"].append(packet)
            else:
                tier_assignments["tier2"].append(packet)
        
        return tier_assignments
    
    def _select_tier(self, burst_size: int) -> str:
        """Select memory tier based on burst size thresholds."""
        if burst_size <= self.burst_thresholds["tier0"]:
            return "tier0"
        elif burst_size <= self.burst_thresholds["tier1"]:
            return "tier1"
        else:
            return "tier2"

    def update_stdp_feedback(self, packets: List[SpikePacket]):
        """Update STDP controller with spike packet statistics."""
        spike_counts = sum(len(packet.data) for packet in packets)
        self.stdp_controller.update_spike_statistics(spike_counts)

# Entry point for testing
if __name__ == "__main__":
    from memory_hierarchy import MemoryHierarchy
    from stdp_controller import STDPController
    from isa_design import SpikePacket
    
    # Simulate test scenario
    hierarchy = MemoryHierarchy()
    stdp_controller = STDPController()
    router = CoherentRoutingLogic(hierarchy, stdp_controller)
    
    test_packets = [
        SpikePacket(data=[1, 2, 3]),
        SpikePacket(data=[4, 5, 6, 7, 8, 9, 10, 11]),
        SpikePacket(data=[12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24])
    ]
    
    assignments = router.route_spikes(test_packets)
    print(f"Tier-0 packets: {len(assignments['tier0'])}")
    print(f"Tier-1 packets: {len(assignments['tier1'])}")
    print(f"Tier-2 packets: {len(assignments['tier2'])}")
    print(f"STDP update: {stdp_controller.spike_statistics}")