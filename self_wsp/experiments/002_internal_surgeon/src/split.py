TRAIN = "rg_bitwise_arithmetic rg_count_bits rg_fraction_simplification rg_binary_alternation rl_cycle_counting rl_division rl_add_multiple_divisible_counting if_number_placeholders if_first_word_answer if_english_capital if_no_comma if_end_checker".split()
DEV = "rg_color_cube_rotation rg_caesar_cipher rl_anti_palindromic_substring_counting rl_bounded_subarray_counting if_json_format if_number_bullet_lists".split()
CONTROL = {
    "train": ["rg_chain_sum", "if_quotation"],
    "dev": ["rg_family_relationships", "if_english_lowercase"],
}
