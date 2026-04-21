def concatenate_scenarios(self, segments):
    concatenated = []
    for i, segment in enumerate(segments):
        if i > 0:
            # Smooth transition from previous segment
            transition = self.create_smooth_bridge(
                end_state=concatenated[-1].final_state,
                start_state=segment.initial_state,
                transition_length=50  # frames
            )
            concatenated.append(transition)
        concatenated.append(segment)
    return concatenated