---
date: "2026-12-03"
type: master-index
category: coding
tags:
  - leetcode
  - coding-index
  - algorithm-patterns
  - amazon
  - google
---

# Master Index: LeetCode Patterns & Coding Solutions

> Master catalog of all **399 LeetCode problem solutions** (**352 unique problems** — **51 Easy · 262 Medium · 86 Hard**) across **15 algorithmic chapters**, plus **45 language guides** and **5 advanced data structure deep-dives**, with multi-language implementations in Python 3, C++, and Java.

## Table of Contents

- [01. Arrays & Hashing (19 problems)](#01-arrays-hashing)
- [02. Two Pointers (18 problems)](#02-two-pointers)
- [03. Sliding Window (39 problems)](#03-sliding-window)
- [04. Stack (24 problems)](#04-stack)
- [05. Queue (13 problems)](#05-queue)
- [06. Binary Search (17 problems)](#06-binary-search)
- [07. Linked List (15 problems)](#07-linked-list)
- [08. Trees (26 problems)](#08-trees)
- [09. Heap & Priority Queue (22 problems)](#09-heap-priority-queue)
- [10. Backtracking (37 problems)](#10-backtracking)
- [11. Graphs (25 problems)](#11-graphs)
- [12. Dynamic Programming (72 problems)](#12-dynamic-programming)
- [13. Greedy (48 problems)](#13-greedy)
- [14. Bit Manipulation (16 problems)](#14-bit-manipulation)
- [15. Languages (45 technical guides)](#15-languages)
- [16. Advanced Data Structures (5 guides + 8 problems)](#16-advanced-data-structures)

---

## 01. Arrays & Hashing (19 Problems) {#01-arrays-hashing}

> Hash maps, frequency counters, prefix sums, matrix manipulation, and sorting tricks.  
> 👉 [**Read Pattern Guide**](01.%20Arrays%20%26%20Hashing/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 1** | Two Sum | `Easy` | `Amazon (Top #1 Classic), Google, Meta, Apple, Microsoft` | [LeetCode 1 - Two Sum](01.%20Arrays%20%26%20Hashing/LeetCode%201%20-%20Two%20Sum.md) |
| **LC 15** | 3Sum | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Apple, Microsoft` | [LeetCode 15 - 3Sum](01.%20Arrays%20%26%20Hashing/LeetCode%2015%20-%203Sum.md) |
| **LC 36** | Valid Sudoku | `Medium` | `Amazon (Top Classic), Google, Microsoft, Apple` | [LeetCode 36 - Valid Sudoku](01.%20Arrays%20%26%20Hashing/LeetCode%2036%20-%20Valid%20Sudoku.md) |
| **LC 41** | First Missing Positive | `Hard` | `Google (Signature Hard), Amazon, Meta, Microsoft, Apple` | [LeetCode 41 - First Missing Positive](01.%20Arrays%20%26%20Hashing/LeetCode%2041%20-%20First%20Missing%20Positive.md) |
| **LC 48** | Rotate Image | `Medium` | `Amazon, Meta, Apple, Microsoft, Google` | [LeetCode 48 - Rotate Image](01.%20Arrays%20%26%20Hashing/LeetCode%2048%20-%20Rotate%20Image.md) |
| **LC 49** | Group Anagrams | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Apple, Microsoft` | [LeetCode 49 - Group Anagrams](01.%20Arrays%20%26%20Hashing/LeetCode%2049%20-%20Group%20Anagrams.md) |
| **LC 54** | Spiral Matrix | `Medium` | `Amazon, Google, Microsoft, Meta, Apple` | [LeetCode 54 - Spiral Matrix](01.%20Arrays%20%26%20Hashing/LeetCode%2054%20-%20Spiral%20Matrix.md) |
| **LC 56** | Merge Intervals | `Medium` | `Amazon (Top #1 Interval Problem), Google, Meta, Microsoft` | [LeetCode 56 - Merge Intervals](01.%20Arrays%20%26%20Hashing/LeetCode%2056%20-%20Merge%20Intervals.md) |
| **LC 68** | Text Justification | `Hard` | `Google (Signature Hard), Amazon, Meta, Apple, Microsoft` | [LeetCode 68 - Text Justification](01.%20Arrays%20%26%20Hashing/LeetCode%2068%20-%20Text%20Justification.md) |
| **LC 128** | Longest Consecutive Sequence | `Medium` | `Amazon, Google (Top Classic), Meta, Microsoft, Bloomberg` | [LeetCode 128 - Longest Consecutive Sequence](01.%20Arrays%20%26%20Hashing/LeetCode%20128%20-%20Longest%20Consecutive%20Sequence.md) |
| **LC 217** | Contains Duplicate | `Easy` | `Amazon, Apple, Google, Microsoft, Meta` | [LeetCode 217 - Contains Duplicate](01.%20Arrays%20%26%20Hashing/LeetCode%20217%20-%20Contains%20Duplicate.md) |
| **LC 238** | Product of Array Except Self | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Apple, Microsoft` | [LeetCode 238 - Product of Array Except Self](01.%20Arrays%20%26%20Hashing/LeetCode%20238%20-%20Product%20of%20Array%20Except%20Self.md) |
| **LC 242** | Valid Anagram | `Easy` | `Amazon, Google, Meta, Microsoft, Apple, Uber` | [LeetCode 242 - Valid Anagram](01.%20Arrays%20%26%20Hashing/LeetCode%20242%20-%20Valid%20Anagram.md) |
| **LC 253** | Meeting Rooms II | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Microsoft, Bloomberg` | [LeetCode 253 - Meeting Rooms II](01.%20Arrays%20%26%20Hashing/LeetCode%20253%20-%20Meeting%20Rooms%20II.md) |
| **LC 271** | Encode and Decode Strings | `Medium` | `Meta (Top Classic), Google, Amazon, Uber` | [LeetCode 271 - Encode and Decode Strings](01.%20Arrays%20%26%20Hashing/LeetCode%20271%20-%20Encode%20and%20Decode%20Strings.md) |
| **LC 347** | Top K Frequent Elements | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Microsoft, Apple` | [LeetCode 347 - Top K Frequent Elements](01.%20Arrays%20%26%20Hashing/LeetCode%20347%20-%20Top%20K%20Frequent%20Elements.md) |
| **LC 380** | Insert Delete GetRandom O(1) | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Microsoft` | [LeetCode 380 - Insert Delete GetRandom O(1)](01.%20Arrays%20%26%20Hashing/LeetCode%20380%20-%20Insert%20Delete%20GetRandom%20O%281%29.md) |
| **LC 560** | Subarray Sum Equals K | `Medium` | `Meta (Top #1 Classic), Google, Amazon, Microsoft, Bloomberg` | [LeetCode 560 - Subarray Sum Equals K](01.%20Arrays%20%26%20Hashing/LeetCode%20560%20-%20Subarray%20Sum%20Equals%20K.md) |
| **LC 937** | Reorder Data in Log Files | `Medium` | `Amazon (Top #1 Classic Signature Question), Microsoft, Google` | [LeetCode 937 - Reorder Data in Log Files](01.%20Arrays%20%26%20Hashing/LeetCode%20937%20-%20Reorder%20Data%20in%20Log%20Files.md) |

---

## 02. Two Pointers (18 Problems) {#02-two-pointers}

> Inward-converging pointers, fast/slow runners, sorted array transformations, and partition strategies.  
> 👉 [**Read Pattern Guide**](02.%20Two%20Pointers/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 75** | Sort Colors (Dutch National Flag) | `Medium` | `Amazon (Top Classic), Google, Microsoft, Apple` | [LeetCode 75 - Sort Colors](02.%20Two%20Pointers/LeetCode%2075%20-%20Sort%20Colors.md) |
| **LC 88** | Merge Sorted Array | `Easy` | `Meta (#1 Most Asked), Google, Amazon, Microsoft` | [LeetCode 88 - Merge Sorted Array](02.%20Two%20Pointers/LeetCode%2088%20-%20Merge%20Sorted%20Array.md) |
| **LC 125** | Valid Palindrome | `Easy` | `Meta (#1 Warm-up), Amazon, Apple, Microsoft` | [LeetCode 125 - Valid Palindrome](02.%20Two%20Pointers/LeetCode%20125%20-%20Valid%20Palindrome.md) |
| **LC 167** | Two Sum II - Input Array Is Sorted | `Medium` | `Amazon, Google, Meta, Apple` | [LeetCode 167 - Two Sum II - Input Array Is Sorted](02.%20Two%20Pointers/LeetCode%20167%20-%20Two%20Sum%20II%20-%20Input%20Array%20Is%20Sorted.md) |
| **LC 321** | Create Maximum Number | `Hard` | `Google, Amazon, Meta` | [LeetCode 321 - Create Maximum Number](02.%20Two%20Pointers/LeetCode%20321%20-%20Create%20Maximum%20Number.md) |
| **LC 443** | String Compression | `Medium` | `Amazon (Top #1 In-Place String), Google, Meta, Microsoft` | [LeetCode 443 - String Compression](02.%20Two%20Pointers/LeetCode%20443%20-%20String%20Compression.md) |
| **LC 457** | Circular Array Loop | `Medium` | `Google, Amazon, Microsoft` | [LeetCode 457 - Circular Array Loop](02.%20Two%20Pointers/LeetCode%20457%20-%20Circular%20Array%20Loop.md) |
| **LC 475** | Heaters | `Medium` | `Google, Amazon` | [LeetCode 475 - Heaters](02.%20Two%20Pointers/LeetCode%20475%20-%20Heaters.md) |
| **LC 532** | K-diff Pairs in an Array | `Medium` | `Amazon, Google, Microsoft` | [LeetCode 532 - K-diff Pairs in an Array](02.%20Two%20Pointers/LeetCode%20532%20-%20K-diff%20Pairs%20in%20an%20Array.md) |
| **LC 567** | Permutation in String | `Medium` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 567 - Permutation in String](02.%20Two%20Pointers/LeetCode%20567%20-%20Permutation%20in%20String.md) |
| **LC 581** | Shortest Unsorted Continuous Subarray | `Medium` | `Amazon, Google, Meta, Microsoft` | [LeetCode 581 - Shortest Unsorted Continuous Subarray](02.%20Two%20Pointers/LeetCode%20581%20-%20Shortest%20Unsorted%20Continuous%20Subarray.md) |
| **LC 611** | Valid Triangle Number | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 611 - Valid Triangle Number](02.%20Two%20Pointers/LeetCode%20611%20-%20Valid%20Triangle%20Number.md) |
| **LC 633** | Sum of Square Numbers | `Medium` | `Google, Amazon, Microsoft, Bloomberg` | [LeetCode 633 - Sum of Square Numbers](02.%20Two%20Pointers/LeetCode%20633%20-%20Sum%20of%20Square%20Numbers.md) |
| **LC 658** | Find K Closest Elements | `Medium` | `Google, Amazon, Meta, Microsoft, Bloomberg` | [LeetCode 658 - Find K Closest Elements](02.%20Two%20Pointers/LeetCode%20658%20-%20Find%20K%20Closest%20Elements.md) |
| **LC 763** | Partition Labels | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Microsoft` | [LeetCode 763 - Partition Labels](02.%20Two%20Pointers/LeetCode%20763%20-%20Partition%20Labels.md) |
| **LC 923** | 3Sum With Multiplicity | `Medium` | `Google, Amazon, Bloomberg` | [LeetCode 923 - 3Sum With Multiplicity](02.%20Two%20Pointers/LeetCode%20923%20-%203Sum%20With%20Multiplicity.md) |
| **LC 1574** | Shortest Subarray to be Removed to Make Array Sorted | `Medium` | `Google, Amazon, Bloomberg` | [LeetCode 1574 - Shortest Subarray to be Removed to Make Array Sorted](02.%20Two%20Pointers/LeetCode%201574%20-%20Shortest%20Subarray%20to%20be%20Removed%20to%20Make%20Array%20Sorted.md) |
| **LC 1679** | Max Number of K-Sum Pairs | `Medium` | `Amazon, Google, Meta, Apple` | [LeetCode 1679 - Max Number of K-Sum Pairs](02.%20Two%20Pointers/LeetCode%201679%20-%20Max%20Number%20of%20K-Sum%20Pairs.md) |

---

## 03. Sliding Window (39 Problems) {#03-sliding-window}

> Fixed and dynamic size windows, monotonic deques, substring frequencies, and constraint optimization.  
> 👉 [**Read Pattern Guide**](03.%20Sliding%20Window/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 3** | Longest Substring Without Repeating Characters | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Microsoft, Apple` | [LeetCode 3 - Longest Substring Without Repeating Characters](03.%20Sliding%20Window/LeetCode%203%20-%20Longest%20Substring%20Without%20Repeating%20Characters.md) |
| **LC 30** | Substring with Concatenation of All Words | `Hard` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 30 - Substring with Concatenation of All Words](03.%20Sliding%20Window/LeetCode%2030%20-%20Substring%20with%20Concatenation%20of%20All%20Words.md) |
| **LC 76** | Minimum Window Substring | `Hard` | `Amazon, Google, Meta, Microsoft, Apple, Uber, Airbnb` | [LeetCode 76 - Minimum Window Substring](03.%20Sliding%20Window/LeetCode%2076%20-%20Minimum%20Window%20Substring.md) |
| **LC 159** | Longest Substring with At Most Two Distinct Characters | `Medium` | `Google, Amazon, Meta` | [LeetCode 159 - Longest Substring with At Most Two Distinct Characters](03.%20Sliding%20Window/LeetCode%20159%20-%20Longest%20Substring%20with%20At%20Most%20Two%20Distinct%20Characters.md) |
| **LC 187** | Repeated DNA Sequences | `Medium` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 187 - Repeated DNA Sequences](03.%20Sliding%20Window/LeetCode%20187%20-%20Repeated%20DNA%20Sequences.md) |
| **LC 209** | Minimum Size Subarray Sum | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 209 - Minimum Size Subarray Sum](03.%20Sliding%20Window/LeetCode%20209%20-%20Minimum%20Size%20Subarray%20Sum.md) |
| **LC 219** | Contains Duplicate II | `Easy` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 219 - Contains Duplicate II](03.%20Sliding%20Window/LeetCode%20219%20-%20Contains%20Duplicate%20II.md) |
| **LC 220** | Contains Duplicate III | `Hard` | `Google (Signature Problem), Amazon, Meta, Microsoft` | [LeetCode 220 - Contains Duplicate III](03.%20Sliding%20Window/LeetCode%20220%20-%20Contains%20Duplicate%20III.md) |
| **LC 239** | Sliding Window Maximum | `Hard` | `Amazon, Google, Meta, Microsoft, Apple, ByteDance, Bloomberg` | [LeetCode 239 - Sliding Window Maximum](03.%20Sliding%20Window/LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) |
| **LC 340** | Longest Substring with At Most K Distinct Characters | `Medium` | `Google, Meta, Amazon, Uber` | [LeetCode 340 - Longest Substring with At Most K Distinct Characters](03.%20Sliding%20Window/LeetCode%20340%20-%20Longest%20Substring%20with%20At%20Most%20K%20Distinct%20Characters.md) |
| **LC 395** | Longest Substring with At Least K Repeating Characters | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Baidu` | [LeetCode 395 - Longest Substring with At Least K Repeating Characters](03.%20Sliding%20Window/LeetCode%20395%20-%20Longest%20Substring%20with%20At%20Least%20K%20Repeating%20Characters.md) |
| **LC 413** | Arithmetic Slices | `Medium` | `Amazon, Google, Microsoft, Meta, Cisco` | [LeetCode 413 - Arithmetic Slices](03.%20Sliding%20Window/LeetCode%20413%20-%20Arithmetic%20Slices.md) |
| **LC 424** | Longest Repeating Character Replacement | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Uber, Bloomberg` | [LeetCode 424 - Longest Repeating Character Replacement](03.%20Sliding%20Window/LeetCode%20424%20-%20Longest%20Repeating%20Character%20Replacement.md) |
| **LC 438** | Find All Anagrams in a String | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 438 - Find All Anagrams in a String](03.%20Sliding%20Window/LeetCode%20438%20-%20Find%20All%20Anagrams%20in%20a%20String.md) |
| **LC 567** | Permutation in String | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, ByteDance, Bloomberg` | [LeetCode 567 - Permutation in String](03.%20Sliding%20Window/LeetCode%20567%20-%20Permutation%20in%20String.md) |
| **LC 594** | Longest Harmonious Subsequence | `Easy` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 594 - Longest Harmonious Subsequence](03.%20Sliding%20Window/LeetCode%20594%20-%20Longest%20Harmonious%20Subsequence.md) |
| **LC 643** | Maximum Average Subarray I | `Easy` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 643 - Maximum Average Subarray I](03.%20Sliding%20Window/LeetCode%20643%20-%20Maximum%20Average%20Subarray%20I.md) |
| **LC 658** | Find K Closest Elements | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 658 - Find K Closest Elements](03.%20Sliding%20Window/LeetCode%20658%20-%20Find%20K%20Closest%20Elements.md) |
| **LC 713** | Subarray Product Less Than K | `Medium` | `Amazon, Google, Meta, Microsoft, Bloomberg, Apple` | [LeetCode 713 - Subarray Product Less Than K](03.%20Sliding%20Window/LeetCode%20713%20-%20Subarray%20Product%20Less%20Than%20K.md) |
| **LC 862** | Shortest Subarray with Sum at Least K | `Hard` | `Google, Amazon, Meta, Microsoft, ByteDance` | [LeetCode 862 - Shortest Subarray with Sum at Least K](03.%20Sliding%20Window/LeetCode%20862%20-%20Shortest%20Subarray%20with%20Sum%20at%20Least%20K.md) |
| **LC 904** | Fruit Into Baskets | `Medium` | `Google, Amazon, Meta, Microsoft, Apple` | [LeetCode 904 - Fruit Into Baskets](03.%20Sliding%20Window/LeetCode%20904%20-%20Fruit%20Into%20Baskets.md) |
| **LC 930** | Binary Subarrays With Sum | `Medium` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 930 - Binary Subarrays With Sum](03.%20Sliding%20Window/LeetCode%20930%20-%20Binary%20Subarrays%20With%20Sum.md) |
| **LC 992** | Subarrays with K Different Integers | `Hard` | `Amazon, Google (Signature Hard)` | [LeetCode 992 - Subarrays with K Different Integers](03.%20Sliding%20Window/LeetCode%20992%20-%20Subarrays%20with%20K%20Different%20Integers.md) |
| **LC 1004** | Max Consecutive Ones III | `Medium` | `Meta (Top Favorite), Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1004 - Max Consecutive Ones III](03.%20Sliding%20Window/LeetCode%201004%20-%20Max%20Consecutive%20Ones%20III.md) |
| **LC 1052** | Grumpy Bookstore Owner | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1052 - Grumpy Bookstore Owner](03.%20Sliding%20Window/LeetCode%201052%20-%20Grumpy%20Bookstore%20Owner.md) |
| **LC 1248** | Count Number of Nice Subarrays | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1248 - Count Number of Nice Subarrays](03.%20Sliding%20Window/LeetCode%201248%20-%20Count%20Number%20of%20Nice%20Subarrays.md) |
| **LC 1297** | Maximum Number of Occurrences of a Substring | `Medium` | `Google, Amazon, Microsoft` | [LeetCode 1297 - Maximum Number of Occurrences of a Substring](03.%20Sliding%20Window/LeetCode%201297%20-%20Maximum%20Number%20of%20Occurrences%20of%20a%20Substring.md) |
| **LC 1343** | Number of Sub-arrays of Size K and Average Greater than or Equal to Threshold | `Medium` | `Amazon, Google, Microsoft` | [LeetCode 1343 - Number of Sub-arrays of Size K and Average Greater than or Equal to Threshold](03.%20Sliding%20Window/LeetCode%201343%20-%20Number%20of%20Sub-arrays%20of%20Size%20K%20and%20Average%20Greater%20than%20or%20Equal%20to%20Threshold.md) |
| **LC 1358** | Number of Substrings Containing All Three Characters | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1358 - Number of Substrings Containing All Three Characters](03.%20Sliding%20Window/LeetCode%201358%20-%20Number%20of%20Substrings%20Containing%20All%20Three%20Characters.md) |
| **LC 1423** | Maximum Points You Can Obtain from Cards | `Medium` | `Google (Signature Favorite), Amazon, Meta, Microsoft, Apple` | [LeetCode 1423 - Maximum Points You Can Obtain from Cards](03.%20Sliding%20Window/LeetCode%201423%20-%20Maximum%20Points%20You%20Can%20Obtain%20from%20Cards.md) |
| **LC 1438** | Longest Continuous Subarray With Absolute Diff Less Than or Equal to Limit | `Medium` | `Google (Signature Problem), Uber, Meta, Amazon, Microsoft` | [LeetCode 1438 - Longest Continuous Subarray With Absolute Diff Less Than or Equal to Limit](03.%20Sliding%20Window/LeetCode%201438%20-%20Longest%20Continuous%20Subarray%20With%20Absolute%20Diff%20Less%20Than%20or%20Equal%20to%20Limit.md) |
| **LC 1456** | Maximum Number of Vowels in a Substring of Given Length | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1456 - Maximum Number of Vowels in a Substring of Given Length](03.%20Sliding%20Window/LeetCode%201456%20-%20Maximum%20Number%20of%20Vowels%20in%20a%20Substring%20of%20Given%20Length.md) |
| **LC 1658** | Minimum Operations to Reduce X to Zero | `Medium` | `Amazon, Google, Meta, Bloomberg` | [LeetCode 1658 - Minimum Operations to Reduce X to Zero](03.%20Sliding%20Window/LeetCode%201658%20-%20Minimum%20Operations%20to%20Reduce%20X%20to%20Zero.md) |
| **LC 2024** | Maximize the Confusion of an Exam | `Medium` | `Amazon, Google, Microsoft` | [LeetCode 2024 - Maximize the Confusion of an Exam](03.%20Sliding%20Window/LeetCode%202024%20-%20Maximize%20the%20Confusion%20of%20an%20Exam.md) |
| **LC 2134** | Minimum Swaps to Group All 1’s Together II | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 2134 - Minimum Swaps to Group All 1’s Together II](03.%20Sliding%20Window/LeetCode%202134%20-%20Minimum%20Swaps%20to%20Group%20All%201%E2%80%99s%20Together%20II.md) |
| **LC 2260** | Minimum Consecutive Cards to Pick Up | `Medium` | `Amazon, Google, Microsoft` | [LeetCode 2260 - Minimum Consecutive Cards to Pick Up](03.%20Sliding%20Window/LeetCode%202260%20-%20Minimum%20Consecutive%20Cards%20to%20Pick%20Up.md) |
| **LC 2760** | Longest Even Odd Subarray With Threshold | `Easy` | `Amazon, Google, Microsoft, Adobe` | [LeetCode 2760 - Longest Even Odd Subarray With Threshold](03.%20Sliding%20Window/LeetCode%202760%20-%20Longest%20Even%20Odd%20Subarray%20With%20Threshold.md) |
| **LC 3095** | Shortest Subarray With OR at Least K I | `Easy` | `Amazon, Google, Meta, Microsoft` | [LeetCode 3095 - Shortest Subarray With OR at Least K I](03.%20Sliding%20Window/LeetCode%203095%20-%20Shortest%20Subarray%20With%20OR%20at%20Least%20K%20I.md) |
| **LC 3191** | Minimum Operations to Make Binary Array Elements Equal to One I | `Medium` | `Amazon, Google, Microsoft, Meta` | [LeetCode 3191 - Minimum Operations to Make Binary Array Elements Equal to One I](03.%20Sliding%20Window/LeetCode%203191%20-%20Minimum%20Operations%20to%20Make%20Binary%20Array%20Elements%20Equal%20to%20One%20I.md) |

---

## 04. Stack (24 Problems) {#04-stack}

> Monotonic stacks, expression evaluators, parenthesis matching, and next greater element patterns.  
> 👉 [**Read Pattern Guide**](04.%20Stack/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 20** | Valid Parentheses | `Easy` | `Amazon (#1 Stack Warm-up), Google, Meta, Microsoft, Apple` | [LeetCode 20 - Valid Parentheses](04.%20Stack/LeetCode%2020%20-%20Valid%20Parentheses.md) |
| **LC 32** | Longest Valid Parentheses | `Hard` | `Amazon, Google, Meta, Microsoft, ByteDance, Bloomberg` | [LeetCode 32 - Longest Valid Parentheses](04.%20Stack/LeetCode%2032%20-%20Longest%20Valid%20Parentheses.md) |
| **LC 42** | Trapping Rain Water | `Hard` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 42 - Trapping Rain Water](04.%20Stack/LeetCode%2042%20-%20Trapping%20Rain%20Water.md) |
| **LC 71** | Simplify Path | `Medium` | `Meta, Google, Amazon, Microsoft, Apple` | [LeetCode 71 - Simplify Path](04.%20Stack/LeetCode%2071%20-%20Simplify%20Path.md) |
| **LC 84** | Largest Rectangle in Histogram | `Hard` | `Amazon (Top Classic), Google, Microsoft, Meta, Apple, Bloomberg` | [LeetCode 84 - Largest Rectangle in Histogram](04.%20Stack/LeetCode%2084%20-%20Largest%20Rectangle%20in%20Histogram.md) |
| **LC 85** | Maximal Rectangle | `Hard` | `Amazon, Google, Microsoft, Meta, Bloomberg, Apple` | [LeetCode 85 - Maximal Rectangle](04.%20Stack/LeetCode%2085%20-%20Maximal%20Rectangle.md) |
| **LC 114** | Flatten Binary Tree to Linked List | `Medium` | `Amazon, Google, Microsoft, Meta, Bloomberg` | [LeetCode 114 - Flatten Binary Tree to Linked List](04.%20Stack/LeetCode%20114%20-%20Flatten%20Binary%20Tree%20to%20Linked%20List.md) |
| **LC 143** | Reorder List | `Medium` | `Amazon, Google, Meta, Microsoft, Bloomberg` | [LeetCode 143 - Reorder List](04.%20Stack/LeetCode%20143%20-%20Reorder%20List.md) |
| **LC 150** | Evaluate Reverse Polish Notation | `Medium` | `Amazon, Google, Microsoft, Meta, Bloomberg, LinkedIn` | [LeetCode 150 - Evaluate Reverse Polish Notation](04.%20Stack/LeetCode%20150%20-%20Evaluate%20Reverse%20Polish%20Notation.md) |
| **LC 155** | Min Stack | `Medium` | `Amazon, Google, Microsoft, Apple, Meta, Bloomberg` | [LeetCode 155 - Min Stack (Single Stack Technique)](04.%20Stack/LeetCode%20155%20-%20Min%20Stack%20%28Single%20Stack%20Technique%29.md) |
| **LC 224** | Basic Calculator | `Hard` | `Google, Meta, Amazon, DoorDash` | [LeetCode 224 - Basic Calculator](04.%20Stack/LeetCode%20224%20-%20Basic%20Calculator.md) |
| **LC 225** | Implement Stack using Queues | `Easy` | `Amazon, Google, Microsoft, Bloomberg, Apple` | [LeetCode 225 - Implement Stack using Queues](04.%20Stack/LeetCode%20225%20-%20Implement%20Stack%20using%20Queues.md) |
| **LC 227** | Basic Calculator II | `Medium` | `Amazon, Google, Microsoft, Meta, Bloomberg, Apple` | [LeetCode 227 - Basic Calculator II](04.%20Stack/LeetCode%20227%20-%20Basic%20Calculator%20II.md) |
| **LC 316** | Remove Duplicate Letters | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 316 - Remove Duplicate Letters](04.%20Stack/LeetCode%20316%20-%20Remove%20Duplicate%20Letters.md) |
| **LC 321** | Create Maximum Number | `Hard` | `Google, Amazon, Apple, Meta` | [LeetCode 321 - Create Maximum Number](04.%20Stack/LeetCode%20321%20-%20Create%20Maximum%20Number.md) |
| **LC 394** | Decode String | `Medium` | `Google, Amazon, Meta, Bloomberg, Microsoft, Cisco` | [LeetCode 394 - Decode String](04.%20Stack/LeetCode%20394%20-%20Decode%20String.md) |
| **LC 402** | Remove K Digits | `Medium` | `Amazon, Google, Microsoft, Bloomberg, Meta` | [LeetCode 402 - Remove K Digits](04.%20Stack/LeetCode%20402%20-%20Remove%20K%20Digits.md) |
| **LC 456** | 132 Pattern | `Medium` | `Amazon, Google, Microsoft, Meta, Bloomberg` | [LeetCode 456 - 132 Pattern](04.%20Stack/LeetCode%20456%20-%20132%20Pattern.md) |
| **LC 581** | Shortest Unsorted Continuous Subarray | `Medium` | `Amazon, Google, Microsoft, Meta, Bloomberg` | [LeetCode 581 - Shortest Unsorted Continuous Subarray](04.%20Stack/LeetCode%20581%20-%20Shortest%20Unsorted%20Continuous%20Subarray.md) |
| **LC 654** | Maximum Binary Tree | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 654 - Maximum Binary Tree](04.%20Stack/LeetCode%20654%20-%20Maximum%20Binary%20Tree.md) |
| **LC 735** | Asteroid Collision | `Medium` | `Meta, Amazon, DoorDash, Google` | [LeetCode 735 - Asteroid Collision](04.%20Stack/LeetCode%20735%20-%20Asteroid%20Collision.md) |
| **LC 739** | Daily Temperatures | `Medium` | `Amazon (Top #1 Monotonic Stack), Google, Meta` | [LeetCode 739 - Daily Temperatures](04.%20Stack/LeetCode%20739%20-%20Daily%20Temperatures.md) |
| **LC 901** | Online Stock Span | `Medium` | `Amazon, Google, Microsoft, Bloomberg, Meta` | [LeetCode 901 - Online Stock Span](04.%20Stack/LeetCode%20901%20-%20Online%20Stock%20Span.md) |
| **LC 1249** | Minimum Remove to Make Valid Parentheses | `Medium` | `Meta, Amazon, Google, Bloomberg, TikTok` | [LeetCode 1249 - Minimum Remove to Make Valid Parentheses](04.%20Stack/LeetCode%201249%20-%20Minimum%20Remove%20to%20Make%20Valid%20Parentheses.md) |

---

## 05. Queue (13 Problems) {#05-queue}

> FIFO scheduling, circular queues, rate limiting hit counters, and shortest subarray monotonic queues.  
> 👉 [**Read Pattern Guide**](05.%20Queue/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 232** | Implement Queue using Stacks | `Easy` | `Amazon, Microsoft, Apple, Google, Bloomberg` | [LeetCode 232 - Implement Queue using Stacks](05.%20Queue/LeetCode%20232%20-%20Implement%20Queue%20using%20Stacks.md) |
| **LC 239** | Sliding Window Maximum | `Hard` | `Amazon (Top #1 Signature Hard), Google, Meta, Microsoft, Apple` | [LeetCode 239 - Sliding Window Maximum](05.%20Queue/LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) |
| **LC 346** | Moving Average from Data Stream | `Easy` | `Google (Top #1 Queue Classic), Amazon, Meta` | [LeetCode 346 - Moving Average from Data Stream](05.%20Queue/LeetCode%20346%20-%20Moving%20Average%20from%20Data%20Stream.md) |
| **LC 362** | Design Hit Counter | `Medium` | `Google (Top Signature Systems Question), Amazon, Stripe, Netflix` | [LeetCode 362 - Design Hit Counter](05.%20Queue/LeetCode%20362%20-%20Design%20Hit%20Counter.md) |
| **LC 622** | Design Circular Queue | `Medium` | `Amazon, Google, Microsoft, Meta` | [LeetCode 622 - Design Circular Queue](05.%20Queue/LeetCode%20622%20-%20Design%20Circular%20Queue.md) |
| **LC 649** | Dota2 Senate | `Medium` | `Google, Amazon, Meta` | [LeetCode 649 - Dota2 Senate](05.%20Queue/LeetCode%20649%20-%20Dota2%20Senate.md) |
| **LC 862** | Shortest Subarray with Sum at Least K | `Hard` | `Google (Signature Hard Classic), Amazon, Meta` | [LeetCode 862 - Shortest Subarray with Sum at Least K](05.%20Queue/LeetCode%20862%20-%20Shortest%20Subarray%20with%20Sum%20at%20Least%20K.md) |
| **LC 918** | Maximum Sum Circular Subarray | `Medium` | `Amazon, Microsoft, Google, Meta` | [LeetCode 918 - Maximum Sum Circular Subarray](05.%20Queue/LeetCode%20918%20-%20Maximum%20Sum%20Circular%20Subarray.md) |
| **LC 933** | Number of Recent Calls | `Easy` | `Google, Amazon, Apple, Bloomberg` | [LeetCode 933 - Number of Recent Calls](05.%20Queue/LeetCode%20933%20-%20Number%20of%20Recent%20Calls.md) |
| **LC 1438** | Longest Continuous Subarray With Absolute Diff Less Than or Equal to Limit | `Medium` | `Google, Amazon, Uber, Microsoft` | [LeetCode 1438 - Longest Continuous Subarray With Absolute Diff Less Than or Equal to Limit](05.%20Queue/LeetCode%201438%20-%20Longest%20Continuous%20Subarray%20With%20Absolute%20Diff%20Less%20Than%20or%20Equal%20to%20Limit.md) |
| **LC 1499** | Max Value of Equation | `Hard` | `Google (Top Asked Signature Hard), Amazon` | [LeetCode 1499 - Max Value of Equation](05.%20Queue/LeetCode%201499%20-%20Max%20Value%20of%20Equation.md) |
| **LC 1696** | Jump Game VI | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1696 - Jump Game VI](05.%20Queue/LeetCode%201696%20-%20Jump%20Game%20VI.md) |
| **LC 1823** | Find the Winner of the Circular Game | `Medium` | `Google, Amazon, Bloomberg, Microsoft` | [LeetCode 1823 - Find the Winner of the Circular Game](05.%20Queue/LeetCode%201823%20-%20Find%20the%20Winner%20of%20the%20Circular%20Game.md) |

---

## 06. Binary Search (17 Problems) {#06-binary-search}

> Search space reduction, monotonic predicate functions, rotated arrays, and boundary detection.  
> 👉 [**Read Pattern Guide**](06.%20Binary%20Search/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 4** | Median of Two Sorted Arrays | `Hard` | `Google (Signature Classic Hard), Amazon, Meta, Apple` | [LeetCode 4 - Median of Two Sorted Arrays](06.%20Binary%20Search/LeetCode%204%20-%20Median%20of%20Two%20Sorted%20Arrays.md) |
| **LC 33** | Search in Rotated Sorted Array | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Microsoft, Apple` | [LeetCode 33 - Search in Rotated Sorted Array](06.%20Binary%20Search/LeetCode%2033%20-%20Search%20in%20Rotated%20Sorted%20Array.md) |
| **LC 34** | Find First and Last Position of Element in Sorted Array | `Medium` | `Google, Amazon, Microsoft, Apple, Bloomberg` | [LeetCode 34 - Find First and Last Position of Element in Sorted Array](06.%20Binary%20Search/LeetCode%2034%20-%20Find%20First%20and%20Last%20Position%20of%20Element%20in%20Sorted%20Array.md) |
| **LC 35** | Search Insert Position | `Easy` | `Google, Amazon, Apple, Microsoft, Bloomberg` | [LeetCode 35 - Search Insert Position](06.%20Binary%20Search/LeetCode%2035%20-%20Search%20Insert%20Position.md) |
| **LC 74** | Search a 2D Matrix | `Medium` | `Amazon, Microsoft, Google, Meta, Bloomberg` | [LeetCode 74 - Search a 2D Matrix](06.%20Binary%20Search/LeetCode%2074%20-%20Search%20a%202D%20Matrix.md) |
| **LC 81** | Search in Rotated Sorted Array II | `Medium` | `Amazon, Meta, Google, Microsoft` | [LeetCode 81 - Search in Rotated Sorted Array II](06.%20Binary%20Search/LeetCode%2081%20-%20Search%20in%20Rotated%20Sorted%20Array%20II.md) |
| **LC 153** | Find Minimum in Rotated Sorted Array | `Medium` | `Amazon (Top Classic), Microsoft, Google, Meta, Apple` | [LeetCode 153 - Find Minimum in Rotated Sorted Array](06.%20Binary%20Search/LeetCode%20153%20-%20Find%20Minimum%20in%20Rotated%20Sorted%20Array.md) |
| **LC 162** | Find Peak Element | `Medium` | `Google, Amazon, Meta, Microsoft, Apple` | [LeetCode 162 - Find Peak Element](06.%20Binary%20Search/LeetCode%20162%20-%20Find%20Peak%20Element.md) |
| **LC 240** | Search a 2D Matrix II | `Medium` | `Amazon, Google, Microsoft, Apple` | [LeetCode 240 - Search a 2D Matrix II](06.%20Binary%20Search/LeetCode%20240%20-%20Search%20a%202D%20Matrix%20II.md) |
| **LC 300** | Longest Increasing Subsequence | `Medium` | `Google (All-Time Classic), Amazon, Meta, Microsoft, Apple` | [LeetCode 300 - Longest Increasing Subsequence](06.%20Binary%20Search/LeetCode%20300%20-%20Longest%20Increasing%20Subsequence.md) |
| **LC 410** | Split Array Largest Sum | `Hard` | `Google (Signature Classic Hard), Amazon, Meta, Microsoft` | [LeetCode 410 - Split Array Largest Sum](06.%20Binary%20Search/LeetCode%20410%20-%20Split%20Array%20Largest%20Sum.md) |
| **LC 528** | Random Pick with Weight | `Medium` | `Meta (#1 Most Asked), Google, Uber, Amazon` | [LeetCode 528 - Random Pick with Weight](06.%20Binary%20Search/LeetCode%20528%20-%20Random%20Pick%20with%20Weight.md) |
| **LC 540** | Single Element in a Sorted Array | `Medium` | `Amazon, Google, Microsoft, Meta` | [LeetCode 540 - Single Element in a Sorted Array](06.%20Binary%20Search/LeetCode%20540%20-%20Single%20Element%20in%20a%20Sorted%20Array.md) |
| **LC 704** | Binary Search | `Easy` | `Google, Amazon, Microsoft, Apple, Meta` | [LeetCode 704 - Binary Search](06.%20Binary%20Search/LeetCode%20704%20-%20Binary%20Search.md) |
| **LC 875** | Koko Eating Bananas | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Microsoft, Apple` | [LeetCode 875 - Koko Eating Bananas](06.%20Binary%20Search/LeetCode%20875%20-%20Koko%20Eating%20Bananas.md) |
| **LC 981** | Time Based Key-Value Store | `Medium` | `Google (Top Signature Systems Question), Amazon, Netflix, Meta` | [LeetCode 981 - Time Based Key-Value Store](06.%20Binary%20Search/LeetCode%20981%20-%20Time%20Based%20Key-Value%20Store.md) |
| **LC 1011** | Capacity To Ship Packages Within D Days | `Medium` | `Amazon (Top Signature Supply Chain Question), Google, Meta` | [LeetCode 1011 - Capacity To Ship Packages Within D Days](06.%20Binary%20Search/LeetCode%201011%20-%20Capacity%20To%20Ship%20Packages%20Within%20D%20Days.md) |

---

## 07. Linked List (15 Problems) {#07-linked-list}

> In-place reversal, Floyd cycle detection, fast & slow pointers, dummy heads, and merge/cache techniques.  
> 👉 [**Read Pattern Guide**](07.%20Linked%20List/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 2** | Add Two Numbers | `Medium` | `Amazon (All-Time Most Asked #1), Google, Meta, Microsoft, Apple` | [LeetCode 2 - Add Two Numbers](07.%20Linked%20List/LeetCode%202%20-%20Add%20Two%20Numbers.md) |
| **LC 19** | Remove Nth Node From End of List | `Medium` | `Amazon, Google, Meta, Apple, Microsoft` | [LeetCode 19 - Remove Nth Node From End of List](07.%20Linked%20List/LeetCode%2019%20-%20Remove%20Nth%20Node%20From%20End%20of%20List.md) |
| **LC 21** | Merge Two Sorted Lists | `Easy` | `Amazon (Top Classic), Microsoft, Google, Apple, Meta` | [LeetCode 21 - Merge Two Sorted Lists](07.%20Linked%20List/LeetCode%2021%20-%20Merge%20Two%20Sorted%20Lists.md) |
| **LC 23** | Merge k Sorted Lists | `Hard` | `Amazon (Signature Hard #1), Google, Meta, Microsoft, Apple` | [LeetCode 23 - Merge k Sorted Lists](07.%20Linked%20List/LeetCode%2023%20-%20Merge%20k%20Sorted%20Lists.md) |
| **LC 25** | Reverse Nodes in k-Group | `Hard` | `Amazon (Signature Hard Classic), Google, Microsoft, Meta, Apple` | [LeetCode 25 - Reverse Nodes in k-Group](07.%20Linked%20List/LeetCode%2025%20-%20Reverse%20Nodes%20in%20k-Group.md) |
| **LC 92** | Reverse Linked List II | `Medium` | `Amazon, Google, Meta, Microsoft` | [LeetCode 92 - Reverse Linked List II](07.%20Linked%20List/LeetCode%2092%20-%20Reverse%20Linked%20List%20II.md) |
| **LC 138** | Copy List with Random Pointer | `Medium` | `Amazon (Top #1 Classic Linked List Question), Microsoft` | [LeetCode 138 - Copy List with Random Pointer](07.%20Linked%20List/LeetCode%20138%20-%20Copy%20List%20with%20Random%20Pointer.md) |
| **LC 141** | Linked List Cycle | `Easy` | `Amazon (Top Classic), Microsoft, Google, Apple, Bloomberg` | [LeetCode 141 - Linked List Cycle](07.%20Linked%20List/LeetCode%20141%20-%20Linked%20List%20Cycle.md) |
| **LC 142** | Linked List Cycle II | `Medium` | `Amazon, Microsoft, Apple, Meta` | [LeetCode 142 - Linked List Cycle II](07.%20Linked%20List/LeetCode%20142%20-%20Linked%20List%20Cycle%20II.md) |
| **LC 143** | Reorder List | `Medium` | `Amazon (Top Classic), Google, Meta, Microsoft` | [LeetCode 143 - Reorder List](07.%20Linked%20List/LeetCode%20143%20-%20Reorder%20List.md) |
| **LC 146** | LRU Cache | `Medium` | `Amazon (Top #1 System/LLD Question), Google, Meta, Apple` | [LeetCode 146 - LRU Cache](07.%20Linked%20List/LeetCode%20146%20-%20LRU%20Cache.md) |
| **LC 148** | Sort List | `Medium` | `Google, Amazon, Microsoft, ByteDance` | [LeetCode 148 - Sort List](07.%20Linked%20List/LeetCode%20148%20-%20Sort%20List.md) |
| **LC 206** | Reverse Linked List | `Easy` | `Amazon (Top #1 Classic), Google, Meta, Apple, Microsoft` | [LeetCode 206 - Reverse Linked List](07.%20Linked%20List/LeetCode%20206%20-%20Reverse%20Linked%20List.md) |
| **LC 287** | Find the Duplicate Number | `Medium` | `Amazon (Signature Classic), Google, Microsoft, Meta, Bloomberg` | [LeetCode 287 - Find the Duplicate Number](07.%20Linked%20List/LeetCode%20287%20-%20Find%20the%20Duplicate%20Number.md) |
| **LC 460** | LFU Cache | `Hard` | `Google, Amazon, DoorDash, Microsoft` | [LeetCode 460 - LFU Cache](07.%20Linked%20List/LeetCode%20460%20-%20LFU%20Cache.md) |

---

## 08. Trees (26 Problems) {#08-trees}

> DFS/BFS traversals, lowest common ancestor, path sum validation, tree transformations, and BST/Trie properties.  
> 👉 [**Read Pattern Guide**](08.%20Trees/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 95** | Unique Binary Search Trees II | `Medium` | `Google, Amazon, Microsoft, Bloomberg` | [LeetCode 95 - Unique Binary Search Trees II](08.%20Trees/LeetCode%2095%20-%20Unique%20Binary%20Search%20Trees%20II.md) |
| **LC 96** | Unique Binary Search Trees | `Medium` | `Google, Amazon, Meta, Microsoft, Apple` | [LeetCode 96 - Unique Binary Search Trees](08.%20Trees/LeetCode%2096%20-%20Unique%20Binary%20Search%20Trees.md) |
| **LC 98** | Validate Binary Search Tree | `Medium` | `Amazon (Top Tier Tree Question), Meta, Google, Microsoft` | [LeetCode 98 - Validate Binary Search Tree](08.%20Trees/LeetCode%2098%20-%20Validate%20Binary%20Search%20Tree.md) |
| **LC 99** | Recover Binary Search Tree | `Medium` | `Google, Amazon, Microsoft, Meta` | [LeetCode 99 - Recover Binary Search Tree](08.%20Trees/LeetCode%2099%20-%20Recover%20Binary%20Search%20Tree.md) |
| **LC 102** | Binary Tree Level Order Traversal | `Medium` | `Amazon (#1 Tree BFS), Meta, Google, Microsoft` | [LeetCode 102 - Binary Tree Level Order Traversal](08.%20Trees/LeetCode%20102%20-%20Binary%20Tree%20Level%20Order%20Traversal.md) |
| **LC 104** | Maximum Depth of Binary Tree | `Easy` | `Google, Amazon, LinkedIn, Meta` | [LeetCode 104 - Maximum Depth of Binary Tree](08.%20Trees/LeetCode%20104%20-%20Maximum%20Depth%20of%20Binary%20Tree.md) |
| **LC 105** | Construct Binary Tree from Preorder and Inorder Traversal | `Medium` | `Amazon (Top Tier Tree Interview Question), Google, Meta` | [LeetCode 105 - Construct Binary Tree from Preorder and Inorder Traversal](08.%20Trees/LeetCode%20105%20-%20Construct%20Binary%20Tree%20from%20Preorder%20and%20Inorder%20Traversal.md) |
| **LC 114** | Flatten Binary Tree to Linked List | `Medium` | `Amazon, Google, Meta, Microsoft, Bloomberg` | [LeetCode 114 - Flatten Binary Tree to Linked List](08.%20Trees/LeetCode%20114%20-%20Flatten%20Binary%20Tree%20to%20Linked%20List.md) |
| **LC 124** | Binary Tree Maximum Path Sum | `Hard` | `Meta (All-Time Top #1 Tree Hard), Google, Amazon, Microsoft` | [LeetCode 124 - Binary Tree Maximum Path Sum](08.%20Trees/LeetCode%20124%20-%20Binary%20Tree%20Maximum%20Path%20Sum.md) |
| **LC 129** | Sum Root to Leaf Numbers | `Medium` | `Amazon, Google, Meta, Microsoft, Bloomberg` | [LeetCode 129 - Sum Root to Leaf Numbers](08.%20Trees/LeetCode%20129%20-%20Sum%20Root%20to%20Leaf%20Numbers.md) |
| **LC 199** | Binary Tree Right Side View | `Medium` | `Amazon (Top #1 Tree Classic), Google, Meta` | [LeetCode 199 - Binary Tree Right Side View](08.%20Trees/LeetCode%20199%20-%20Binary%20Tree%20Right%20Side%20View.md) |
| **LC 208** | Implement Trie (Prefix Tree) | `Medium` | `Google (Search Autocomplete & Spell Checking), Amazon` | [LeetCode 208 - Implement Trie (Prefix Tree)](08.%20Trees/LeetCode%20208%20-%20Implement%20Trie%20%28Prefix%20Tree%29.md) |
| **LC 211** | Design Add and Search Words Data Structure | `Medium` | `Google (Wildcard Autocomplete & Pattern Matching), Meta` | [LeetCode 211 - Design Add and Search Words Data Structure](08.%20Trees/LeetCode%20211%20-%20Design%20Add%20and%20Search%20Words%20Data%20Structure.md) |
| **LC 222** | Count Complete Tree Nodes | `Easy` | `Google (Classic Sub-Linear Tree Algorithm), Amazon, Meta` | [LeetCode 222 - Count Complete Tree Nodes](08.%20Trees/LeetCode%20222%20-%20Count%20Complete%20Tree%20Nodes.md) |
| **LC 226** | Invert Binary Tree | `Easy` | `Google, Apple, Meta, Amazon` | [LeetCode 226 - Invert Binary Tree](08.%20Trees/LeetCode%20226%20-%20Invert%20Binary%20Tree.md) |
| **LC 230** | Kth Smallest Element in a BST | `Medium` | `Amazon, Google, Meta, Uber` | [LeetCode 230 - Kth Smallest Element in a BST](08.%20Trees/LeetCode%20230%20-%20Kth%20Smallest%20Element%20in%20a%20BST.md) |
| **LC 235** | Lowest Common Ancestor of a Binary Search Tree | `Medium` | `Amazon (Top Tier Tree Classic), Google, Meta, Microsoft, Apple` | [LeetCode 235 - Lowest Common Ancestor of a Binary Search Tree](08.%20Trees/LeetCode%20235%20-%20Lowest%20Common%20Ancestor%20of%20a%20Binary%20Search%20Tree.md) |
| **LC 236** | Lowest Common Ancestor of a Binary Tree | `Medium` | `Meta (All-Time #1 Tree Classic), Google, Amazon, Microsoft, Apple` | [LeetCode 236 - Lowest Common Ancestor of a Binary Tree](08.%20Trees/LeetCode%20236%20-%20Lowest%20Common%20Ancestor%20of%20a%20Binary%20Tree.md) |
| **LC 297** | Serialize and Deserialize Binary Tree | `Hard` | `Meta (Signature Tree System Design Question), Google, Amazon` | [LeetCode 297 - Serialize and Deserialize Binary Tree](08.%20Trees/LeetCode%20297%20-%20Serialize%20and%20Deserialize%20Binary%20Tree.md) |
| **LC 543** | Diameter of Binary Tree | `Easy` | `Meta (All-Time Top #1 Tree Essential), Amazon, Google` | [LeetCode 543 - Diameter of Binary Tree](08.%20Trees/LeetCode%20543%20-%20Diameter%20of%20Binary%20Tree.md) |
| **LC 863** | All Nodes Distance K in Binary Tree | `Medium` | `Amazon (Top Tier Tree/Graph Question), Meta, Google` | [LeetCode 863 - All Nodes Distance K in Binary Tree](08.%20Trees/LeetCode%20863%20-%20All%20Nodes%20Distance%20K%20in%20Binary%20Tree.md) |
| **LC 987** | Vertical Order Traversal of a Binary Tree | `Hard` | `Meta (Top Tier Tree Question), Amazon, Google, Bloomberg` | [LeetCode 987 - Vertical Order Traversal of a Binary Tree](08.%20Trees/LeetCode%20987%20-%20Vertical%20Order%20Traversal%20of%20a%20Binary%20Tree.md) |
| **LC 993** | Cousins in Binary Tree | `Easy` | `Amazon, Google, Microsoft, Meta` | [LeetCode 993 - Cousins in Binary Tree](08.%20Trees/LeetCode%20993%20-%20Cousins%20in%20Binary%20Tree.md) |
| **LC 1022** | Sum of Root To Leaf Binary Numbers | `Easy` | `Amazon, Google, Microsoft` | [LeetCode 1022 - Sum of Root To Leaf Binary Numbers](08.%20Trees/LeetCode%201022%20-%20Sum%20of%20Root%20To%20Leaf%20Binary%20Numbers.md) |
| **LC 1372** | Longest ZigZag Path in a Binary Tree | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1372 - Longest ZigZag Path in a Binary Tree](08.%20Trees/LeetCode%201372%20-%20Longest%20ZigZag%20Path%20in%20a%20Binary%20Tree.md) |
| **LC 1377** | Frog Position After T Seconds | `Hard` | `Google (Signature Probability on Trees Problem), Amazon` | [LeetCode 1377 - Frog Position After T Seconds](08.%20Trees/LeetCode%201377%20-%20Frog%20Position%20After%20T%20Seconds.md) |

---

## 09. Heap & Priority Queue (22 Problems) {#09-heap-priority-queue}

> Top-K elements, streaming medians, interval scheduling, and greedy priority queues.  
> 👉 [**Read Pattern Guide**](09.%20Heap%20%26%20Priority%20Queue/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 23** | Merge k Sorted Lists | `Hard` | `Amazon (Top Classic), Google, Microsoft, Meta, Apple, Bloomberg` | [LeetCode 23 - Merge k Sorted Lists](09.%20Heap%20%26%20Priority%20Queue/LeetCode%2023%20-%20Merge%20k%20Sorted%20Lists.md) |
| **LC 215** | Kth Largest Element in an Array | `Medium` | `Meta (Top Classic), Amazon, Google, Microsoft, Apple, Bloomberg` | [LeetCode 215 - Kth Largest Element in an Array](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20215%20-%20Kth%20Largest%20Element%20in%20an%20Array.md) |
| **LC 218** | The Skyline Problem | `Hard` | `Google, Amazon, Meta, Microsoft, Apple, Uber` | [LeetCode 218 - The Skyline Problem](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20218%20-%20The%20Skyline%20Problem.md) |
| **LC 239** | Sliding Window Maximum | `Hard` | `Amazon (Top Classic), Google, Meta, Microsoft, Citadel, Bloomberg` | [LeetCode 239 - Sliding Window Maximum](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) |
| **LC 295** | Find Median from Data Stream | `Hard` | `Amazon (Top #1), Google (Top #1), Microsoft, Meta, Apple` | [LeetCode 295 - Find Median from Data Stream](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20295%20-%20Find%20Median%20from%20Data%20Stream.md) |
| **LC 347** | Top K Frequent Elements | `Medium` | `Amazon, Google, Meta, Apple, Bloomberg, Microsoft` | [LeetCode 347 - Top K Frequent Elements](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20347%20-%20Top%20K%20Frequent%20Elements.md) |
| **LC 355** | Design Twitter | `Medium` | `Amazon, Google, Meta, Twitter/X, Apple, Bloomberg` | [LeetCode 355 - Design Twitter](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20355%20-%20Design%20Twitter.md) |
| **LC 373** | Find K Pairs with Smallest Sums | `Medium` | `Google, Amazon, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 373 - Find K Pairs with Smallest Sums](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20373%20-%20Find%20K%20Pairs%20with%20Smallest%20Sums.md) |
| **LC 378** | Kth Smallest Element in a Sorted Matrix | `Medium` | `Amazon, Google, Meta, Microsoft, Bloomberg, Apple` | [LeetCode 378 - Kth Smallest Element in a Sorted Matrix](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20378%20-%20Kth%20Smallest%20Element%20in%20a%20Sorted%20Matrix.md) |
| **LC 451** | Sort Characters By Frequency | `Medium` | `Amazon, Google, Bloomberg, Meta, Microsoft, Apple` | [LeetCode 451 - Sort Characters By Frequency](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20451%20-%20Sort%20Characters%20By%20Frequency.md) |
| **LC 502** | IPO | `Hard` | `Google, Amazon, Microsoft` | [LeetCode 502 - IPO](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20502%20-%20IPO.md) |
| **LC 506** | Relative Ranks | `Easy` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 506 - Relative Ranks](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20506%20-%20Relative%20Ranks.md) |
| **LC 621** | Task Scheduler | `Medium` | `Amazon (Top Classic), Google, Meta, Microsoft, Bloomberg` | [LeetCode 621 - Task Scheduler](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20621%20-%20Task%20Scheduler.md) |
| **LC 692** | Top K Frequent Words | `Medium` | `Amazon (#1 Heap + Tie-Break), Google, Meta, Bloomberg` | [LeetCode 692 - Top K Frequent Words](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20692%20-%20Top%20K%20Frequent%20Words.md) |
| **LC 703** | Kth Largest Element in a Stream | `Easy` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 703 - Kth Largest Element in a Stream](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20703%20-%20Kth%20Largest%20Element%20in%20a%20Stream.md) |
| **LC 743** | Network Delay Time | `Medium` | `Google, Amazon, Meta, Microsoft, Bloomberg` | [LeetCode 743 - Network Delay Time](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20743%20-%20Network%20Delay%20Time.md) |
| **LC 767** | Reorganize String | `Medium` | `Amazon (Top Classic), Google, Meta, Microsoft, Apple` | [LeetCode 767 - Reorganize String](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20767%20-%20Reorganize%20String.md) |
| **LC 862** | Shortest Subarray with Sum at Least K | `Hard` | `Google, Amazon, Meta, Microsoft, Citadel, Bloomberg` | [LeetCode 862 - Shortest Subarray with Sum at Least K](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20862%20-%20Shortest%20Subarray%20with%20Sum%20at%20Least%20K.md) |
| **LC 912** | Sort an Array | `Medium` | `Amazon, Google, Microsoft, Meta, Apple, Bloomberg` | [LeetCode 912 - Sort an Array](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20912%20-%20Sort%20an%20Array.md) |
| **LC 973** | K Closest Points to Origin | `Medium` | `Amazon (All-time Top #1 Heap Problem), Google, Meta` | [LeetCode 973 - K Closest Points to Origin](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20973%20-%20K%20Closest%20Points%20to%20Origin.md) |
| **LC 1438** | Longest Continuous Subarray With Absolute Diff ≤ Limit | `Medium` | `Google, Amazon, Uber, Bloomberg, Meta` | [LeetCode 1438 - Longest Continuous Subarray With Absolute Diff ≤ Limit](09.%20Heap%20%26%20Priority%20Queue/LeetCode%201438%20-%20Longest%20Continuous%20Subarray%20With%20Absolute%20Diff%20%E2%89%A4%20Limit.md) |
| **LC 1642** | Furthest Building You Can Reach | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1642 - Furthest Building You Can Reach](09.%20Heap%20%26%20Priority%20Queue/LeetCode%201642%20-%20Furthest%20Building%20You%20Can%20Reach.md) |

---

## 10. Backtracking (37 Problems) {#10-backtracking}

> State space tree search, permutations, combinations, subset generation, pruning, and constraint satisfaction.  
> 👉 [**Read Pattern Guide**](10.%20Backtracking/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 17** | Letter Combinations of a Phone Number | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 17 - Letter Combinations of a Phone Number](10.%20Backtracking/LeetCode%2017%20-%20Letter%20Combinations%20of%20a%20Phone%20Number.md) |
| **LC 22** | Generate Parentheses | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 22 - Generate Parentheses](10.%20Backtracking/LeetCode%2022%20-%20Generate%20Parentheses.md) |
| **LC 37** | Sudoku Solver | `Hard` | `Google, Amazon, Microsoft, Apple, Bloomberg, Uber` | [LeetCode 37 - Sudoku Solver](10.%20Backtracking/LeetCode%2037%20-%20Sudoku%20Solver.md) |
| **LC 39** | Combination Sum | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Uber, Bloomberg` | [LeetCode 39 - Combination Sum](10.%20Backtracking/LeetCode%2039%20-%20Combination%20Sum.md) |
| **LC 40** | Combination Sum II | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Uber, Bloomberg` | [LeetCode 40 - Combination Sum II](10.%20Backtracking/LeetCode%2040%20-%20Combination%20Sum%20II.md) |
| **LC 46** | Permutations | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg, Uber` | [LeetCode 46 - Permutations](10.%20Backtracking/LeetCode%2046%20-%20Permutations.md) |
| **LC 47** | Permutations II | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Uber, Bloomberg` | [LeetCode 47 - Permutations II](10.%20Backtracking/LeetCode%2047%20-%20Permutations%20II.md) |
| **LC 51** | N-Queens | `Hard` | `Google, Amazon, Meta, Microsoft, Apple, Uber, Bloomberg` | [LeetCode 51 - N-Queens](10.%20Backtracking/LeetCode%2051%20-%20N-Queens.md) |
| **LC 52** | N-Queens II | `Hard` | `Amazon, Google, Microsoft, Meta` | [LeetCode 52 - N-Queens II](10.%20Backtracking/LeetCode%2052%20-%20N-Queens%20II.md) |
| **LC 77** | Combinations | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 77 - Combinations](10.%20Backtracking/LeetCode%2077%20-%20Combinations.md) |
| **LC 78** | Subsets | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg, Uber` | [LeetCode 78 - Subsets](10.%20Backtracking/LeetCode%2078%20-%20Subsets.md) |
| **LC 79** | Word Search | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 79 - Word Search](10.%20Backtracking/LeetCode%2079%20-%20Word%20Search.md) |
| **LC 89** | Gray Code | `Medium` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 89 - Gray Code](10.%20Backtracking/LeetCode%2089%20-%20Gray%20Code.md) |
| **LC 90** | Subsets II | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 90 - Subsets II](10.%20Backtracking/LeetCode%2090%20-%20Subsets%20II.md) |
| **LC 93** | Restore IP Addresses | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 93 - Restore IP Addresses](10.%20Backtracking/LeetCode%2093%20-%20Restore%20IP%20Addresses.md) |
| **LC 95** | Unique Binary Search Trees II | `Medium` | `Amazon, Google, Meta, Microsoft, Bloomberg` | [LeetCode 95 - Unique Binary Search Trees II](10.%20Backtracking/LeetCode%2095%20-%20Unique%20Binary%20Search%20Trees%20II.md) |
| **LC 113** | Path Sum II | `Medium` | `Amazon, Google, Meta, Microsoft, Bloomberg` | [LeetCode 113 - Path Sum II](10.%20Backtracking/LeetCode%20113%20-%20Path%20Sum%20II.md) |
| **LC 131** | Palindrome Partitioning | `Medium` | `Amazon, Google, Meta, Bloomberg, Microsoft, Apple` | [LeetCode 131 - Palindrome Partitioning](10.%20Backtracking/LeetCode%20131%20-%20Palindrome%20Partitioning.md) |
| **LC 140** | Word Break II | `Hard` | `Amazon, Google, Meta, Bloomberg, Microsoft, Uber` | [LeetCode 140 - Word Break II](10.%20Backtracking/LeetCode%20140%20-%20Word%20Break%20II.md) |
| **LC 212** | Word Search II | `Hard` | `Amazon, Google, Meta, Microsoft, Uber, Apple` | [LeetCode 212 - Word Search II](10.%20Backtracking/LeetCode%20212%20-%20Word%20Search%20II.md) |
| **LC 216** | Combination Sum III | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 216 - Combination Sum III](10.%20Backtracking/LeetCode%20216%20-%20Combination%20Sum%20III.md) |
| **LC 257** | Binary Tree Paths | `Easy` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 257 - Binary Tree Paths](10.%20Backtracking/LeetCode%20257%20-%20Binary%20Tree%20Paths.md) |
| **LC 282** | Expression Add Operators | `Hard` | `Google (Signature Hard), Amazon, Meta` | [LeetCode 282 - Expression Add Operators](10.%20Backtracking/LeetCode%20282%20-%20Expression%20Add%20Operators.md) |
| **LC 301** | Remove Invalid Parentheses | `Hard` | `Meta (Top Favorite), Google, Amazon, Uber` | [LeetCode 301 - Remove Invalid Parentheses](10.%20Backtracking/LeetCode%20301%20-%20Remove%20Invalid%20Parentheses.md) |
| **LC 401** | Binary Watch | `Easy` | `Google, Amazon, Apple` | [LeetCode 401 - Binary Watch](10.%20Backtracking/LeetCode%20401%20-%20Binary%20Watch.md) |
| **LC 465** | Optimal Account Balancing | `Hard` | `Google, Uber, Airbnb, Stripe` | [LeetCode 465 - Optimal Account Balancing](10.%20Backtracking/LeetCode%20465%20-%20Optimal%20Account%20Balancing.md) |
| **LC 491** | Non-decreasing Subsequences | `Medium` | `Amazon, Google, Meta, Microsoft` | [LeetCode 491 - Non-decreasing Subsequences](10.%20Backtracking/LeetCode%20491%20-%20Non-decreasing%20Subsequences.md) |
| **LC 494** | Target Sum | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 494 - Target Sum](10.%20Backtracking/LeetCode%20494%20-%20Target%20Sum.md) |
| **LC 638** | Shopping Offers | `Medium` | `Google, Amazon, Uber` | [LeetCode 638 - Shopping Offers](10.%20Backtracking/LeetCode%20638%20-%20Shopping%20Offers.md) |
| **LC 679** | 24 Game | `Hard` | `Google (Signature Question), Meta, Amazon, Microsoft` | [LeetCode 679 - 24 Game](10.%20Backtracking/LeetCode%20679%20-%2024%20Game.md) |
| **LC 698** | Partition to K Equal Sum Subsets | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Uber` | [LeetCode 698 - Partition to K Equal Sum Subsets](10.%20Backtracking/LeetCode%20698%20-%20Partition%20to%20K%20Equal%20Sum%20Subsets.md) |
| **LC 756** | Pyramid Transition Matrix | `Medium` | `Google, Amazon, Uber` | [LeetCode 756 - Pyramid Transition Matrix](10.%20Backtracking/LeetCode%20756%20-%20Pyramid%20Transition%20Matrix.md) |
| **LC 816** | Ambiguous Coordinates | `Medium` | `Google, Amazon` | [LeetCode 816 - Ambiguous Coordinates](10.%20Backtracking/LeetCode%20816%20-%20Ambiguous%20Coordinates.md) |
| **LC 980** | Unique Paths III | `Hard` | `Amazon, Google, Uber, Apple` | [LeetCode 980 - Unique Paths III](10.%20Backtracking/LeetCode%20980%20-%20Unique%20Paths%20III.md) |
| **LC 1079** | Letter Tile Possibilities | `Medium` | `Amazon, Google, Meta, Microsoft` | [LeetCode 1079 - Letter Tile Possibilities](10.%20Backtracking/LeetCode%201079%20-%20Letter%20Tile%20Possibilities.md) |
| **LC 1601** | Maximum Number of Achievable Transfer Requests | `Hard` | `Amazon, Google, Uber` | [LeetCode 1601 - Maximum Number of Achievable Transfer Requests](10.%20Backtracking/LeetCode%201601%20-%20Maximum%20Number%20of%20Achievable%20Transfer%20Requests.md) |
| **LC 1980** | Find Unique Binary String | `Medium` | `Amazon, Google, Meta, Microsoft` | [LeetCode 1980 - Find Unique Binary String](10.%20Backtracking/LeetCode%201980%20-%20Find%20Unique%20Binary%20String.md) |

---

## 11. Graphs (25 Problems) {#11-graphs}

> BFS shortest paths, DFS connectivity, topological sort, Dijkstra, union-find, and bipartite graphs.  
> 👉 [**Read Pattern Guide**](11.%20Graphs/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 127** | Word Ladder | `Hard` | `Amazon (All-Time Signature BFS Classic), Google, Meta` | [LeetCode 127 - Word Ladder](11.%20Graphs/LeetCode%20127%20-%20Word%20Ladder.md) |
| **LC 130** | Surrounded Regions | `Medium` | `Google, Amazon, Meta, Microsoft` | [LeetCode 130 - Surrounded Regions](11.%20Graphs/LeetCode%20130%20-%20Surrounded%20Regions.md) |
| **LC 133** | Clone Graph | `Medium` | `Meta (Signature Graph Deep Copy Question), Amazon, Google` | [LeetCode 133 - Clone Graph](11.%20Graphs/LeetCode%20133%20-%20Clone%20Graph.md) |
| **LC 200** | Number of Islands | `Medium` | `Amazon (Top #1 Graph Classic), Google, Meta, Microsoft, Apple` | [LeetCode 200 - Number of Islands](11.%20Graphs/LeetCode%20200%20-%20Number%20of%20Islands.md) |
| **LC 207** | Course Schedule | `Medium` | `Amazon (All-Time Top #1 Directed Graph Problem), Google, Meta` | [LeetCode 207 - Course Schedule](11.%20Graphs/LeetCode%20207%20-%20Course%20Schedule.md) |
| **LC 210** | Course Schedule II | `Medium` | `Amazon (Top #1 Graph Question), Google, Meta, Microsoft` | [LeetCode 210 - Course Schedule II](11.%20Graphs/LeetCode%20210%20-%20Course%20Schedule%20II.md) |
| **LC 261** | Graph Valid Tree | `Medium` | `Google, Meta, LinkedIn, Amazon` | [LeetCode 261 - Graph Valid Tree](11.%20Graphs/LeetCode%20261%20-%20Graph%20Valid%20Tree.md) |
| **LC 269** | Alien Dictionary | `Hard` | `Meta (All-Time #1 Top Topological Sort Classic), Google` | [LeetCode 269 - Alien Dictionary](11.%20Graphs/LeetCode%20269%20-%20Alien%20Dictionary.md) |
| **LC 317** | Shortest Distance from All Buildings | `Hard` | `Google (All-Time Top #1 Signature Hard Graph Problem), Meta` | [LeetCode 317 - Shortest Distance from All Buildings](11.%20Graphs/LeetCode%20317%20-%20Shortest%20Distance%20from%20All%20Buildings.md) |
| **LC 329** | Longest Increasing Path in a Matrix | `Hard` | `Google (All-Time Top #1 Signature Hard), Amazon, Meta, Microsoft` | [LeetCode 329 - Longest Increasing Path in a Matrix](11.%20Graphs/LeetCode%20329%20-%20Longest%20Increasing%20Path%20in%20a%20Matrix.md) |
| **LC 332** | Reconstruct Itinerary | `Hard` | `Google (Signature Eulerian Path Hard), Amazon, Meta` | [LeetCode 332 - Reconstruct Itinerary](11.%20Graphs/LeetCode%20332%20-%20Reconstruct%20Itinerary.md) |
| **LC 399** | Evaluate Division | `Medium` | `Google (All-Time Signature Variable Relationship Question)` | [LeetCode 399 - Evaluate Division](11.%20Graphs/LeetCode%20399%20-%20Evaluate%20Division.md) |
| **LC 417** | Pacific Atlantic Water Flow | `Medium` | `Google (All-Time Signature Grid Flow Classic), Amazon, Meta` | [LeetCode 417 - Pacific Atlantic Water Flow](11.%20Graphs/LeetCode%20417%20-%20Pacific%20Atlantic%20Water%20Flow.md) |
| **LC 684** | Redundant Connection | `Medium` | `Google, Amazon, Meta, Microsoft` | [LeetCode 684 - Redundant Connection](11.%20Graphs/LeetCode%20684%20-%20Redundant%20Connection.md) |
| **LC 743** | Network Delay Time | `Medium` | `Amazon (Top Tier Dijkstra Classic), Google, Meta, Microsoft` | [LeetCode 743 - Network Delay Time](11.%20Graphs/LeetCode%20743%20-%20Network%20Delay%20Time.md) |
| **LC 785** | Is Graph Bipartite? | `Medium` | `Amazon, Google, Meta, Microsoft` | [LeetCode 785 - Is Graph Bipartite](11.%20Graphs/LeetCode%20785%20-%20Is%20Graph%20Bipartite.md) |
| **LC 787** | Cheapest Flights Within K Stops | `Medium` | `Google, Amazon, Meta, Airbnb` | [LeetCode 787 - Cheapest Flights Within K Stops](11.%20Graphs/LeetCode%20787%20-%20Cheapest%20Flights%20Within%20K%20Stops.md) |
| **LC 815** | Bus Routes | `Hard` | `Google (All-Time Signature Transit Graph Problem), Amazon, Uber` | [LeetCode 815 - Bus Routes](11.%20Graphs/LeetCode%20815%20-%20Bus%20Routes.md) |
| **LC 864** | Shortest Path to Get All Keys | `Hard` | `Google (Signature Multi-Dimensional State BFS), Amazon` | [LeetCode 864 - Shortest Path to Get All Keys](11.%20Graphs/LeetCode%20864%20-%20Shortest%20Path%20to%20Get%20All%20Keys.md) |
| **LC 994** | Rotting Oranges | `Medium` | `Amazon (All-Time #1 Most Frequently Asked Graph Problem)` | [LeetCode 994 - Rotting Oranges](11.%20Graphs/LeetCode%20994%20-%20Rotting%20Oranges.md) |
| **LC 1091** | Shortest Path in Binary Matrix | `Medium` | `Meta (#1 Grid BFS), Amazon, Google, Apple` | [LeetCode 1091 - Shortest Path in Binary Matrix](11.%20Graphs/LeetCode%201091%20-%20Shortest%20Path%20in%20Binary%20Matrix.md) |
| **LC 1192** | Critical Connections in a Network | `Hard` | `Amazon (Signature All-Time Top #1 Hard Graph Problem), Google` | [LeetCode 1192 - Critical Connections in a Network](11.%20Graphs/LeetCode%201192%20-%20Critical%20Connections%20in%20a%20Network.md) |
| **LC 1334** | Find the City With the Smallest Number of Neighbors at a Threshold Distance | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1334 - Find the City With the Smallest Number of Neighbors at a Threshold Distance](11.%20Graphs/LeetCode%201334%20-%20Find%20the%20City%20With%20the%20Smallest%20Number%20of%20Neighbors%20at%20a%20Threshold%20Distance.md) |
| **LC 1584** | Min Cost to Connect All Points | `Medium` | `Amazon, Google, Microsoft, Meta` | [LeetCode 1584 - Min Cost to Connect All Points](11.%20Graphs/LeetCode%201584%20-%20Min%20Cost%20to%20Connect%20All%20Points.md) |
| **LC 2290** | Minimum Obstacle Removal to Reach Corner | `Hard` | `Google (Signature 0-1 BFS Classic), Amazon` | [LeetCode 2290 - Minimum Obstacle Removal to Reach Corner](11.%20Graphs/LeetCode%202290%20-%20Minimum%20Obstacle%20Removal%20to%20Reach%20Corner.md) |

---

## 12. Dynamic Programming (72 Problems) {#12-dynamic-programming}

> 1D/2D memoization, knapsack variants, longest common subsequences, interval DP, and state compression.  
> 👉 [**Read Pattern Guide**](12.%20Dynamic%20Programming/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 5** | Longest Palindromic Substring | `Medium` | `Amazon (Top #1), Microsoft, Google, Meta, Apple, Bloomberg` | [LeetCode 5 - Longest Palindromic Substring](12.%20Dynamic%20Programming/LeetCode%205%20-%20Longest%20Palindromic%20Substring.md) |
| **LC 10** | Regular Expression Matching | `Hard` | `Google, Meta, Amazon, Microsoft, Apple, Bloomberg, Uber` | [LeetCode 10 - Regular Expression Matching](12.%20Dynamic%20Programming/LeetCode%2010%20-%20Regular%20Expression%20Matching.md) |
| **LC 22** | Generate Parentheses | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Adobe` | [LeetCode 22 - Generate Parentheses](12.%20Dynamic%20Programming/LeetCode%2022%20-%20Generate%20Parentheses.md) |
| **LC 32** | Longest Valid Parentheses | `Hard` | `Amazon, Google, Meta, Microsoft, Bloomberg, ByteDance` | [LeetCode 32 - Longest Valid Parentheses](12.%20Dynamic%20Programming/LeetCode%2032%20-%20Longest%20Valid%20Parentheses.md) |
| **LC 42** | Trapping Rain Water | `Hard` | `Amazon (Top #1), Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 42 - Trapping Rain Water](12.%20Dynamic%20Programming/LeetCode%2042%20-%20Trapping%20Rain%20Water.md) |
| **LC 44** | Wildcard Matching | `Hard` | `Meta, Google, Amazon, Microsoft, Bloomberg, ByteDance` | [LeetCode 44 - Wildcard Matching](12.%20Dynamic%20Programming/LeetCode%2044%20-%20Wildcard%20Matching.md) |
| **LC 45** | Jump Game II | `Medium` | `Amazon, Meta, Google, Microsoft, Apple, Uber` | [LeetCode 45 - Jump Game II](12.%20Dynamic%20Programming/LeetCode%2045%20-%20Jump%20Game%20II.md) |
| **LC 53** | Maximum Subarray | `Medium` | `Amazon (Top #1), Microsoft, Apple, Google, Meta, Bloomberg` | [LeetCode 53 - Maximum Subarray](12.%20Dynamic%20Programming/LeetCode%2053%20-%20Maximum%20Subarray.md) |
| **LC 55** | Jump Game | `Medium` | `Amazon, Google, Meta, Apple, Microsoft, Bloomberg` | [LeetCode 55 - Jump Game](12.%20Dynamic%20Programming/LeetCode%2055%20-%20Jump%20Game.md) |
| **LC 62** | Unique Paths | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 62 - Unique Paths](12.%20Dynamic%20Programming/LeetCode%2062%20-%20Unique%20Paths.md) |
| **LC 63** | Unique Paths II | `Medium` | `Amazon, Google, Meta, Microsoft, Bloomberg` | [LeetCode 63 - Unique Paths II](12.%20Dynamic%20Programming/LeetCode%2063%20-%20Unique%20Paths%20II.md) |
| **LC 64** | Minimum Path Sum | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 64 - Minimum Path Sum](12.%20Dynamic%20Programming/LeetCode%2064%20-%20Minimum%20Path%20Sum.md) |
| **LC 70** | Climbing Stairs | `Easy` | `Amazon (Top #1), Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 70 - Climbing Stairs](12.%20Dynamic%20Programming/LeetCode%2070%20-%20Climbing%20Stairs.md) |
| **LC 72** | Edit Distance | `Medium` | `Google, Amazon, Meta, Microsoft, Apple, Uber` | [LeetCode 72 - Edit Distance](12.%20Dynamic%20Programming/LeetCode%2072%20-%20Edit%20Distance.md) |
| **LC 85** | Maximal Rectangle | `Hard` | `Amazon, Google, Meta, Microsoft, Apple, ByteDance` | [LeetCode 85 - Maximal Rectangle](12.%20Dynamic%20Programming/LeetCode%2085%20-%20Maximal%20Rectangle.md) |
| **LC 91** | Decode Ways | `Medium` | `Meta, Google, Amazon, Microsoft, Bloomberg, Apple, Uber` | [LeetCode 91 - Decode Ways](12.%20Dynamic%20Programming/LeetCode%2091%20-%20Decode%20Ways.md) |
| **LC 95** | Unique Binary Search Trees II | `Medium` | `Amazon, Google, Bloomberg, Microsoft, Uber` | [LeetCode 95 - Unique Binary Search Trees II](12.%20Dynamic%20Programming/LeetCode%2095%20-%20Unique%20Binary%20Search%20Trees%20II.md) |
| **LC 96** | Unique Binary Search Trees | `Medium` | `Google, Amazon, Meta, Microsoft, Apple, Adobe` | [LeetCode 96 - Unique Binary Search Trees](12.%20Dynamic%20Programming/LeetCode%2096%20-%20Unique%20Binary%20Search%20Trees.md) |
| **LC 97** | Interleaving String | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Uber, Bloomberg` | [LeetCode 97 - Interleaving String](12.%20Dynamic%20Programming/LeetCode%2097%20-%20Interleaving%20String.md) |
| **LC 115** | Distinct Subsequences | `Hard` | `Amazon, Google, Bloomberg, Microsoft, Uber` | [LeetCode 115 - Distinct Subsequences](12.%20Dynamic%20Programming/LeetCode%20115%20-%20Distinct%20Subsequences.md) |
| **LC 118** | Pascal's Triangle | `Easy` | `Amazon, Apple, Google, Bloomberg, Microsoft, Meta` | [LeetCode 118 - Pascal’s Triangle](12.%20Dynamic%20Programming/LeetCode%20118%20-%20Pascal%E2%80%99s%20Triangle.md) |
| **LC 119** | Pascal's Triangle II | `Easy` | `Amazon, Apple, Google, Microsoft, Bloomberg` | [LeetCode 119 - Pascal’s Triangle II](12.%20Dynamic%20Programming/LeetCode%20119%20-%20Pascal%E2%80%99s%20Triangle%20II.md) |
| **LC 120** | Triangle | `Medium` | `Amazon, Apple, Google, Bloomberg, Microsoft` | [LeetCode 120 - Triangle](12.%20Dynamic%20Programming/LeetCode%20120%20-%20Triangle.md) |
| **LC 121** | Best Time to Buy and Sell Stock | `Easy` | `Amazon, Apple, Google, Meta, Microsoft, Bloomberg` | [LeetCode 121 - Best Time to Buy and Sell Stock](12.%20Dynamic%20Programming/LeetCode%20121%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock.md) |
| **LC 122** | Best Time to Buy and Sell Stock II | `Medium` | `Amazon, Google, Meta, Bloomberg, Microsoft` | [LeetCode 122 - Best Time to Buy and Sell Stock II](12.%20Dynamic%20Programming/LeetCode%20122%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20II.md) |
| **LC 123** | Best Time to Buy and Sell Stock III | `Hard` | `Amazon, Google, Meta, Microsoft, Citadel, Bloomberg` | [LeetCode 123 - Best Time to Buy and Sell Stock III](12.%20Dynamic%20Programming/LeetCode%20123%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20III.md) |
| **LC 124** | Binary Tree Maximum Path Sum | `Hard` | `Meta (Signature Hard #1), Google, Amazon, Microsoft` | [LeetCode 124 - Binary Tree Maximum Path Sum](12.%20Dynamic%20Programming/LeetCode%20124%20-%20Binary%20Tree%20Maximum%20Path%20Sum.md) |
| **LC 131** | Palindrome Partitioning | `Medium` | `Amazon, Google, Meta, Microsoft, Bloomberg, Apple` | [LeetCode 131 - Palindrome Partitioning](12.%20Dynamic%20Programming/LeetCode%20131%20-%20Palindrome%20Partitioning.md) |
| **LC 132** | Palindrome Partitioning II | `Hard` | `Amazon, Google, Meta, Bloomberg, Microsoft` | [LeetCode 132 - Palindrome Partitioning II](12.%20Dynamic%20Programming/LeetCode%20132%20-%20Palindrome%20Partitioning%20II.md) |
| **LC 139** | Word Break | `Medium` | `Amazon, Meta, Google, Microsoft, Bloomberg, Apple` | [LeetCode 139 - Word Break](12.%20Dynamic%20Programming/LeetCode%20139%20-%20Word%20Break.md) |
| **LC 140** | Word Break II | `Hard` | `Amazon, Bloomberg, Meta, Google, Microsoft, Apple` | [LeetCode 140 - Word Break II](12.%20Dynamic%20Programming/LeetCode%20140%20-%20Word%20Break%20II.md) |
| **LC 152** | Maximum Product Subarray | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, LinkedIn` | [LeetCode 152 - Maximum Product Subarray](12.%20Dynamic%20Programming/LeetCode%20152%20-%20Maximum%20Product%20Subarray.md) |
| **LC 174** | Dungeon Game | `Hard` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 174 - Dungeon Game](12.%20Dynamic%20Programming/LeetCode%20174%20-%20Dungeon%20Game.md) |
| **LC 188** | Best Time to Buy and Sell Stock IV | `Hard` | `Amazon, Google, Meta, Bloomberg, Microsoft` | [LeetCode 188 - Best Time to Buy and Sell Stock IV](12.%20Dynamic%20Programming/LeetCode%20188%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20IV.md) |
| **LC 198** | House Robber | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 198 - House Robber](12.%20Dynamic%20Programming/LeetCode%20198%20-%20House%20Robber.md) |
| **LC 213** | House Robber II | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 213 - House Robber II](12.%20Dynamic%20Programming/LeetCode%20213%20-%20House%20Robber%20II.md) |
| **LC 221** | Maximal Square | `Medium` | `Amazon, Google, Meta, Apple, Microsoft, Bloomberg` | [LeetCode 221 - Maximal Square](12.%20Dynamic%20Programming/LeetCode%20221%20-%20Maximal%20Square.md) |
| **LC 241** | Different Ways to Add Parentheses | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 241 - Different Ways to Add Parentheses](12.%20Dynamic%20Programming/LeetCode%20241%20-%20Different%20Ways%20to%20Add%20Parentheses.md) |
| **LC 279** | Perfect Squares | `Medium` | `Amazon, Google, Microsoft, Bloomberg, Apple` | [LeetCode 279 - Perfect Squares](12.%20Dynamic%20Programming/LeetCode%20279%20-%20Perfect%20Squares.md) |
| **LC 309** | Best Time to Buy and Sell Stock with Cooldown | `Medium` | `Google, Amazon, Meta, Apple` | [LeetCode 309 - Best Time to Buy and Sell Stock with Cooldown](12.%20Dynamic%20Programming/LeetCode%20309%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20with%20Cooldown.md) |
| **LC 312** | Burst Balloons | `Hard` | `Amazon, Google, Meta, Microsoft, Bloomberg, Apple` | [LeetCode 312 - Burst Balloons](12.%20Dynamic%20Programming/LeetCode%20312%20-%20Burst%20Balloons.md) |
| **LC 313** | Super Ugly Number | `Medium` | `Google, Amazon, Microsoft, Bloomberg` | [LeetCode 313 - Super Ugly Number](12.%20Dynamic%20Programming/LeetCode%20313%20-%20Super%20Ugly%20Number.md) |
| **LC 322** | Coin Change | `Medium` | `Amazon (Top DP problem), Google, Meta, Microsoft, Apple` | [LeetCode 322 - Coin Change](12.%20Dynamic%20Programming/LeetCode%20322%20-%20Coin%20Change.md) |
| **LC 337** | House Robber III (DP on Trees) | `Medium` | `Amazon, Google, Meta, Microsoft, Uber, Apple` | [LeetCode 337 - House Robber III (DP on Trees)](12.%20Dynamic%20Programming/LeetCode%20337%20-%20House%20Robber%20III%20%28DP%20on%20Trees%29.md) |
| **LC 338** | Counting Bits | `Easy` | `Amazon, Google, Meta, Apple, Microsoft` | [LeetCode 338 - Counting Bits](12.%20Dynamic%20Programming/LeetCode%20338%20-%20Counting%20Bits.md) |
| **LC 354** | Russian Doll Envelopes | `Hard` | `Google, Amazon, Meta, Microsoft, ByteDance` | [LeetCode 354 - Russian Doll Envelopes](12.%20Dynamic%20Programming/LeetCode%20354%20-%20Russian%20Doll%20Envelopes.md) |
| **LC 368** | Largest Divisible Subset | `Medium` | `Google, Amazon, Meta, Microsoft, Apple` | [LeetCode 368 - Largest Divisible Subset](12.%20Dynamic%20Programming/LeetCode%20368%20-%20Largest%20Divisible%20Subset.md) |
| **LC 375** | Guess Number Higher or Lower II | `Medium` | `Google, Amazon, Microsoft, Uber` | [LeetCode 375 - Guess Number Higher or Lower II](12.%20Dynamic%20Programming/LeetCode%20375%20-%20Guess%20Number%20Higher%20or%20Lower%20II.md) |
| **LC 377** | Combination Sum IV | `Medium` | `Google, Amazon, Meta, Microsoft, Apple` | [LeetCode 377 - Combination Sum IV](12.%20Dynamic%20Programming/LeetCode%20377%20-%20Combination%20Sum%20IV.md) |
| **LC 392** | Is Subsequence | `Easy` | `Amazon, Google, Meta, Microsoft, Bloomberg` | [LeetCode 392 - Is Subsequence](12.%20Dynamic%20Programming/LeetCode%20392%20-%20Is%20Subsequence.md) |
| **LC 396** | Rotate Function | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 396 - Rotate Function](12.%20Dynamic%20Programming/LeetCode%20396%20-%20Rotate%20Function.md) |
| **LC 403** | Frog Jump | `Hard` | `Google, Amazon, Meta, Bloomberg, Microsoft` | [LeetCode 403 - Frog Jump](12.%20Dynamic%20Programming/LeetCode%20403%20-%20Frog%20Jump.md) |
| **LC 410** | Split Array Largest Sum | `Hard` | `Google, Amazon, Meta, Microsoft, ByteDance, Apple` | [LeetCode 410 - Split Array Largest Sum](12.%20Dynamic%20Programming/LeetCode%20410%20-%20Split%20Array%20Largest%20Sum.md) |
| **LC 413** | Arithmetic Slices | `Medium` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 413 - Arithmetic Slices](12.%20Dynamic%20Programming/LeetCode%20413%20-%20Arithmetic%20Slices.md) |
| **LC 416** | Partition Equal Subset Sum | `Medium` | `Amazon, Meta, Google, Microsoft, Apple, Bloomberg` | [LeetCode 416 - Partition Equal Subset Sum](12.%20Dynamic%20Programming/LeetCode%20416%20-%20Partition%20Equal%20Subset%20Sum.md) |
| **LC 435** | Non-overlapping Intervals | `Medium` | `Meta, Amazon, Google, Microsoft, Bloomberg` | [LeetCode 435 - Non-overlapping Intervals](12.%20Dynamic%20Programming/LeetCode%20435%20-%20Non-overlapping%20Intervals.md) |
| **LC 446** | Arithmetic Slices II (Subsequence) | `Hard` | `Google, Amazon, Meta, Apple, ByteDance` | [LeetCode 446 - Arithmetic Slices II (Subsequence)](12.%20Dynamic%20Programming/LeetCode%20446%20-%20Arithmetic%20Slices%20II%20%28Subsequence%29.md) |
| **LC 466** | Count The Repetitions | `Hard` | `Google, Meta, Microsoft` | [LeetCode 466 - Count The Repetitions](12.%20Dynamic%20Programming/LeetCode%20466%20-%20Count%20The%20Repetitions.md) |
| **LC 472** | Concatenated Words | `Hard` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 472 - Concatenated Words](12.%20Dynamic%20Programming/LeetCode%20472%20-%20Concatenated%20Words.md) |
| **LC 486** | Predict the Winner | `Medium` | `Google, Amazon, Meta, Microsoft` | [LeetCode 486 - Predict the Winner](12.%20Dynamic%20Programming/LeetCode%20486%20-%20Predict%20the%20Winner.md) |
| **LC 494** | Target Sum | `Medium` | `Amazon, Meta, Google, Microsoft, Apple, Bloomberg` | [LeetCode 494 - Target Sum](12.%20Dynamic%20Programming/LeetCode%20494%20-%20Target%20Sum.md) |
| **LC 509** | Fibonacci Number | `Easy` | `Amazon, Apple, Google, Microsoft, Meta` | [LeetCode 509 - Fibonacci Number](12.%20Dynamic%20Programming/LeetCode%20509%20-%20Fibonacci%20Number.md) |
| **LC 516** | Longest Palindromic Subsequence | `Medium` | `Amazon, Meta, Google, Microsoft, Bloomberg` | [LeetCode 516 - Longest Palindromic Subsequence](12.%20Dynamic%20Programming/LeetCode%20516%20-%20Longest%20Palindromic%20Subsequence.md) |
| **LC 518** | Coin Change II | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 518 - Coin Change II](12.%20Dynamic%20Programming/LeetCode%20518%20-%20Coin%20Change%20II.md) |
| **LC 542** | 01 Matrix | `Medium` | `Google, Amazon, Meta, Microsoft, Apple, Uber` | [LeetCode 542 - 01 Matrix](12.%20Dynamic%20Programming/LeetCode%20542%20-%2001%20Matrix.md) |
| **LC 553** | Optimal Division | `Medium` | `Amazon, Microsoft, Google` | [LeetCode 553 - Optimal Division](12.%20Dynamic%20Programming/LeetCode%20553%20-%20Optimal%20Division.md) |
| **LC 638** | Shopping Offers | `Medium` | `Google, Amazon, Microsoft` | [LeetCode 638 - Shopping Offers](12.%20Dynamic%20Programming/LeetCode%20638%20-%20Shopping%20Offers.md) |
| **LC 646** | Maximum Length of Pair Chain | `Medium` | `Amazon, Google, Meta, Microsoft` | [LeetCode 646 - Maximum Length of Pair Chain](12.%20Dynamic%20Programming/LeetCode%20646%20-%20Maximum%20Length%20of%20Pair%20Chain.md) |
| **LC 647** | Palindromic Substrings | `Medium` | `Meta, Google, Amazon, LinkedIn` | [LeetCode 647 - Palindromic Substrings](12.%20Dynamic%20Programming/LeetCode%20647%20-%20Palindromic%20Substrings.md) |
| **LC 746** | Min Cost Climbing Stairs | `Easy` | `Amazon, Google, Microsoft, Apple` | [LeetCode 746 - Min Cost Climbing Stairs](12.%20Dynamic%20Programming/LeetCode%20746%20-%20Min%20Cost%20Climbing%20Stairs.md) |
| **LC 1143** | Longest Common Subsequence | `Medium` | `Amazon, Google, Microsoft, Meta, Apple, Bloomberg` | [LeetCode 1143 - Longest Common Subsequence](12.%20Dynamic%20Programming/LeetCode%201143%20-%20Longest%20Common%20Subsequence.md) |
| **LC 1235** | Maximum Profit in Job Scheduling | `Hard` | `Google (Signature DP Hard), Amazon (Top #1), Meta` | [LeetCode 1235 - Maximum Profit in Job Scheduling](12.%20Dynamic%20Programming/LeetCode%201235%20-%20Maximum%20Profit%20in%20Job%20Scheduling.md) |

---

## 13. Greedy (48 Problems) {#13-greedy}

> Locally optimal choice paradigms, interval scheduling, jump games, and exchange arguments.  
> 👉 [**Read Pattern Guide**](13.%20Greedy/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 11** | Container With Most Water | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Microsoft, Apple` | [LeetCode 11 - Container With Most Water](13.%20Greedy/LeetCode%2011%20-%20Container%20With%20Most%20Water.md) |
| **LC 44** | Wildcard Matching | `Hard` | `Google, Amazon, Meta, Microsoft, Apple, ByteDance` | [LeetCode 44 - Wildcard Matching](13.%20Greedy/LeetCode%2044%20-%20Wildcard%20Matching.md) |
| **LC 45** | Jump Game II | `Medium` | `Amazon (Signature Top 5), Google, Meta, Microsoft, Apple` | [LeetCode 45 - Jump Game II](13.%20Greedy/LeetCode%2045%20-%20Jump%20Game%20II.md) |
| **LC 55** | Jump Game | `Medium` | `Amazon (Top #1 Classic), Google, Meta, Microsoft, Apple` | [LeetCode 55 - Jump Game](13.%20Greedy/LeetCode%2055%20-%20Jump%20Game.md) |
| **LC 57** | Insert Interval | `Medium` | `Google (#1 Interval Classic), Meta, LinkedIn, Amazon` | [LeetCode 57 - Insert Interval](13.%20Greedy/LeetCode%2057%20-%20Insert%20Interval.md) |
| **LC 122** | Best Time to Buy and Sell Stock II | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 122 - Best Time to Buy and Sell Stock II](13.%20Greedy/LeetCode%20122%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20II.md) |
| **LC 134** | Gas Station | `Medium` | `Amazon (Top Classic), Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 134 - Gas Station](13.%20Greedy/LeetCode%20134%20-%20Gas%20Station.md) |
| **LC 135** | Candy | `Hard` | `Google (Signature Greedy Hard), Amazon, Meta, Apple, Microsoft` | [LeetCode 135 - Candy](13.%20Greedy/LeetCode%20135%20-%20Candy.md) |
| **LC 179** | Largest Number | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 179 - Largest Number](13.%20Greedy/LeetCode%20179%20-%20Largest%20Number.md) |
| **LC 252** | Meeting Rooms | `Easy` | `Meta, Amazon, Google, Bloomberg` | [LeetCode 252 - Meeting Rooms](13.%20Greedy/LeetCode%20252%20-%20Meeting%20Rooms.md) |
| **LC 316** | Remove Duplicate Letters | `Medium` | `Google, Amazon, Meta, Microsoft, Apple, ByteDance` | [LeetCode 316 - Remove Duplicate Letters](13.%20Greedy/LeetCode%20316%20-%20Remove%20Duplicate%20Letters.md) |
| **LC 321** | Create Maximum Number | `Hard` | `Google, Amazon, Microsoft, Meta, Apple` | [LeetCode 321 - Create Maximum Number](13.%20Greedy/LeetCode%20321%20-%20Create%20Maximum%20Number.md) |
| **LC 330** | Patching Array | `Hard` | `Google, Amazon, Microsoft, Meta` | [LeetCode 330 - Patching Array](13.%20Greedy/LeetCode%20330%20-%20Patching%20Array.md) |
| **LC 334** | Increasing Triplet Subsequence | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 334 - Increasing Triplet Subsequence](13.%20Greedy/LeetCode%20334%20-%20Increasing%20Triplet%20Subsequence.md) |
| **LC 402** | Remove K Digits | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, ByteDance` | [LeetCode 402 - Remove K Digits](13.%20Greedy/LeetCode%20402%20-%20Remove%20K%20Digits.md) |
| **LC 406** | Queue Reconstruction by Height | `Medium` | `Google (Signature Classic), Amazon, Meta` | [LeetCode 406 - Queue Reconstruction by Height](13.%20Greedy/LeetCode%20406%20-%20Queue%20Reconstruction%20by%20Height.md) |
| **LC 409** | Longest Palindrome | `Easy` | `Amazon, Google, Microsoft, Apple, Bloomberg` | [LeetCode 409 - Longest Palindrome](13.%20Greedy/LeetCode%20409%20-%20Longest%20Palindrome.md) |
| **LC 410** | Split Array Largest Sum | `Hard` | `Google (Signature Classic), Amazon, Meta, Microsoft, Apple` | [LeetCode 410 - Split Array Largest Sum](13.%20Greedy/LeetCode%20410%20-%20Split%20Array%20Largest%20Sum.md) |
| **LC 435** | Non-overlapping Intervals | `Medium` | `Amazon (Signature Classic), Google, Meta, Microsoft, Apple` | [LeetCode 435 - Non-overlapping Intervals](13.%20Greedy/LeetCode%20435%20-%20Non-overlapping%20Intervals.md) |
| **LC 452** | Minimum Number of Arrows to Burst Balloons | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 452 - Minimum Number of Arrows to Burst Balloons](13.%20Greedy/LeetCode%20452%20-%20Minimum%20Number%20of%20Arrows%20to%20Burst%20Balloons.md) |
| **LC 581** | Shortest Unsorted Continuous Subarray | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 581 - Shortest Unsorted Continuous Subarray](13.%20Greedy/LeetCode%20581%20-%20Shortest%20Unsorted%20Continuous%20Subarray.md) |
| **LC 605** | Can Place Flowers | `Easy` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 605 - Can Place Flowers](13.%20Greedy/LeetCode%20605%20-%20Can%20Place%20Flowers.md) |
| **LC 611** | Valid Triangle Number | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 611 - Valid Triangle Number](13.%20Greedy/LeetCode%20611%20-%20Valid%20Triangle%20Number.md) |
| **LC 621** | Task Scheduler | `Medium` | `Amazon (Signature Classic), Google, Meta, Microsoft, Apple` | [LeetCode 621 - Task Scheduler](13.%20Greedy/LeetCode%20621%20-%20Task%20Scheduler.md) |
| **LC 646** | Maximum Length of Pair Chain | `Medium` | `Amazon, Google, Meta, Microsoft, Apple` | [LeetCode 646 - Maximum Length of Pair Chain](13.%20Greedy/LeetCode%20646%20-%20Maximum%20Length%20of%20Pair%20Chain.md) |
| **LC 659** | Split Array into Consecutive Subsequences | `Medium` | `Google, Amazon, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 659 - Split Array into Consecutive Subsequences](13.%20Greedy/LeetCode%20659%20-%20Split%20Array%20into%20Consecutive%20Subsequences.md) |
| **LC 670** | Maximum Swap | `Medium` | `Meta (Signature Top 1), Amazon, Google, Microsoft, Apple` | [LeetCode 670 - Maximum Swap](13.%20Greedy/LeetCode%20670%20-%20Maximum%20Swap.md) |
| **LC 678** | Valid Parenthesis String | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, ByteDance` | [LeetCode 678 - Valid Parenthesis String](13.%20Greedy/LeetCode%20678%20-%20Valid%20Parenthesis%20String.md) |
| **LC 680** | Valid Palindrome II | `Easy` | `Meta (Signature Top 1), Amazon, Google, Microsoft, Apple` | [LeetCode 680 - Valid Palindrome II](13.%20Greedy/LeetCode%20680%20-%20Valid%20Palindrome%20II.md) |
| **LC 714** | Best Time to Buy and Sell Stock with Transaction Fee | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Bloomberg` | [LeetCode 714 - Best Time to Buy and Sell Stock with Transaction Fee](13.%20Greedy/LeetCode%20714%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20with%20Transaction%20Fee.md) |
| **LC 738** | Monotone Increasing Digits | `Medium` | `Amazon, Google, Microsoft, Meta, Bloomberg, Adobe` | [LeetCode 738 - Monotone Increasing Digits](13.%20Greedy/LeetCode%20738%20-%20Monotone%20Increasing%20Digits.md) |
| **LC 763** | Partition Labels | `Medium` | `Amazon, Google, Meta, Microsoft, Apple, Uber` | [LeetCode 763 - Partition Labels](13.%20Greedy/LeetCode%20763%20-%20Partition%20Labels.md) |
| **LC 767** | Reorganize String | `Medium` | `Amazon, Meta, Google, Microsoft, Uber, Bloomberg` | [LeetCode 767 - Reorganize String](13.%20Greedy/LeetCode%20767%20-%20Reorganize%20String.md) |
| **LC 769** | Max Chunks To Make Sorted | `Medium` | `Google, Amazon, Adobe, Microsoft` | [LeetCode 769 - Max Chunks To Make Sorted](13.%20Greedy/LeetCode%20769%20-%20Max%20Chunks%20To%20Make%20Sorted.md) |
| **LC 781** | Rabbits in Forest | `Medium` | `Amazon, Google, Bloomberg, Microsoft` | [LeetCode 781 - Rabbits in Forest](13.%20Greedy/LeetCode%20781%20-%20Rabbits%20in%20Forest.md) |
| **LC 807** | Max Increase to Keep City Skyline | `Medium` | `Google, Amazon, Adobe, Apple` | [LeetCode 807 - Max Increase to Keep City Skyline](13.%20Greedy/LeetCode%20807%20-%20Max%20Increase%20to%20Keep%20City%20Skyline.md) |
| **LC 860** | Lemonade Change | `Easy` | `Amazon, Google, Bloomberg, Microsoft` | [LeetCode 860 - Lemonade Change](13.%20Greedy/LeetCode%20860%20-%20Lemonade%20Change.md) |
| **LC 861** | Score After Flipping Matrix | `Medium` | `Google, Amazon, Microsoft` | [LeetCode 861 - Score After Flipping Matrix](13.%20Greedy/LeetCode%20861%20-%20Score%20After%20Flipping%20Matrix.md) |
| **LC 881** | Boats to Save People | `Medium` | `Amazon, Google, Uber, Salesforce, Apple` | [LeetCode 881 - Boats to Save People](13.%20Greedy/LeetCode%20881%20-%20Boats%20to%20Save%20People.md) |
| **LC 921** | Minimum Add to Make Parentheses Valid | `Medium` | `Meta, Amazon, Bloomberg, Microsoft, Google` | [LeetCode 921 - Minimum Add to Make Parentheses Valid](13.%20Greedy/LeetCode%20921%20-%20Minimum%20Add%20to%20Make%20Parentheses%20Valid.md) |
| **LC 1005** | Maximize Sum Of Array After K Negations | `Easy` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1005 - Maximize Sum Of Array After K Negations](13.%20Greedy/LeetCode%201005%20-%20Maximize%20Sum%20Of%20Array%20After%20K%20Negations.md) |
| **LC 1024** | Video Stitching | `Medium` | `Amazon, Google, Meta, Apple, ByteDance` | [LeetCode 1024 - Video Stitching](13.%20Greedy/LeetCode%201024%20-%20Video%20Stitching.md) |
| **LC 1090** | Largest Values From Labels | `Medium` | `Amazon, Google, Microsoft` | [LeetCode 1090 - Largest Values From Labels](13.%20Greedy/LeetCode%201090%20-%20Largest%20Values%20From%20Labels.md) |
| **LC 1221** | Split a String in Balanced Strings | `Easy` | `Amazon, Google, Microsoft, Apple` | [LeetCode 1221 - Split a String in Balanced Strings](13.%20Greedy/LeetCode%201221%20-%20Split%20a%20String%20in%20Balanced%20Strings.md) |
| **LC 1338** | Reduce Array Size to The Half | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1338 - Reduce Array Size to The Half](13.%20Greedy/LeetCode%201338%20-%20Reduce%20Array%20Size%20to%20The%20Half.md) |
| **LC 1353** | Maximum Number of Events That Can Be Attended | `Medium` | `Google, Amazon, Microsoft, Meta, Uber` | [LeetCode 1353 - Maximum Number of Events That Can Be Attended](13.%20Greedy/LeetCode%201353%20-%20Maximum%20Number%20of%20Events%20That%20Can%20Be%20Attended.md) |
| **LC 1386** | Cinema Seat Allocation | `Medium` | `Amazon, Google, Microsoft, Bloomberg` | [LeetCode 1386 - Cinema Seat Allocation](13.%20Greedy/LeetCode%201386%20-%20Cinema%20Seat%20Allocation.md) |
| **LC 1403** | Minimum Subsequence in Non-Increasing Order | `Easy` | `Amazon, Google, Microsoft` | [LeetCode 1403 - Minimum Subsequence in Non-Increasing Order](13.%20Greedy/LeetCode%201403%20-%20Minimum%20Subsequence%20in%20Non-Increasing%20Order.md) |

---

## 14. Bit Manipulation (16 Problems) {#14-bit-manipulation}

> Bitwise XOR/AND/OR tricks, bitmasks, 2's complement properties, and subset bitmasking.  
> 👉 [**Read Pattern Guide**](14.%20Bit%20Manipulation/pattern.md)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 7** | Reverse Integer | `Medium` | `Amazon, Apple, Meta, Adobe` | [LeetCode 7 - Reverse Integer](14.%20Bit%20Manipulation/LeetCode%207%20-%20Reverse%20Integer.md) |
| **LC 89** | Gray Code | `Medium` | `Amazon, Google, Microsoft, Apple` | [LeetCode 89 - Gray Code](14.%20Bit%20Manipulation/LeetCode%2089%20-%20Gray%20Code.md) |
| **LC 136** | Single Number | `Easy` | `Amazon (All-Time Most Asked), Google, Microsoft, Apple, Meta` | [LeetCode 136 - Single Number](14.%20Bit%20Manipulation/LeetCode%20136%20-%20Single%20Number.md) |
| **LC 137** | Single Number II | `Medium` | `Google (Signature Bit Question), Amazon, Apple` | [LeetCode 137 - Single Number II](14.%20Bit%20Manipulation/LeetCode%20137%20-%20Single%20Number%20II.md) |
| **LC 187** | Repeated DNA Sequences | `Medium` | `Google, Amazon, LinkedIn, Apple` | [LeetCode 187 - Repeated DNA Sequences](14.%20Bit%20Manipulation/LeetCode%20187%20-%20Repeated%20DNA%20Sequences.md) |
| **LC 190** | Reverse Bits | `Easy` | `Google, Amazon, Apple, Microsoft` | [LeetCode 190 - Reverse Bits](14.%20Bit%20Manipulation/LeetCode%20190%20-%20Reverse%20Bits.md) |
| **LC 191** | Number of 1 Bits (Hamming Weight) | `Easy` | `Amazon, Google, Microsoft, Apple, Meta` | [LeetCode 191 - Number of 1 Bits](14.%20Bit%20Manipulation/LeetCode%20191%20-%20Number%20of%201%20Bits.md) |
| **LC 201** | Bitwise AND of Numbers Range | `Medium` | `Google, Amazon, Microsoft, ByteDance` | [LeetCode 201 - Bitwise AND of Numbers Range](14.%20Bit%20Manipulation/LeetCode%20201%20-%20Bitwise%20AND%20of%20Numbers%20Range.md) |
| **LC 260** | Single Number III | `Medium` | `Google, Amazon, Microsoft, Meta` | [LeetCode 260 - Single Number III](14.%20Bit%20Manipulation/LeetCode%20260%20-%20Single%20Number%20III.md) |
| **LC 268** | Missing Number | `Easy` | `Amazon (All-Time Classic), Microsoft, Google, Apple, Meta` | [LeetCode 268 - Missing Number](14.%20Bit%20Manipulation/LeetCode%20268%20-%20Missing%20Number.md) |
| **LC 338** | Counting Bits | `Easy` | `Amazon, Google, Microsoft, Apple, Meta` | [LeetCode 338 - Counting Bits](14.%20Bit%20Manipulation/LeetCode%20338%20-%20Counting%20Bits.md) |
| **LC 371** | Sum of Two Integers | `Medium` | `Google, Amazon, Microsoft, Apple` | [LeetCode 371 - Sum of Two Integers](14.%20Bit%20Manipulation/LeetCode%20371%20-%20Sum%20of%20Two%20Integers.md) |
| **LC 393** | UTF-8 Validation | `Medium` | `Google (Top Signature Systems Question), Amazon, Apple, Meta` | [LeetCode 393 - UTF-8 Validation](14.%20Bit%20Manipulation/LeetCode%20393%20-%20UTF-8%20Validation.md) |
| **LC 847** | Shortest Path Visiting All Nodes | `Hard` | `Google (Signature Classic Hard), Amazon, Meta` | [LeetCode 847 - Shortest Path Visiting All Nodes](14.%20Bit%20Manipulation/LeetCode%20847%20-%20Shortest%20Path%20Visiting%20All%20Nodes.md) |
| **LC 1125** | Smallest Sufficient Team | `Hard` | `Google, Amazon, Meta, Uber` | [LeetCode 1125 - Smallest Sufficient Team](14.%20Bit%20Manipulation/LeetCode%201125%20-%20Smallest%20Sufficient%20Team.md) |
| **LC 1318** | Minimum Flips to Make a OR b Equal to c | `Medium` | `Google, Amazon, Microsoft` | [LeetCode 1318 - Minimum Flips to Make a OR b Equal to c](14.%20Bit%20Manipulation/LeetCode%201318%20-%20Minimum%20Flips%20to%20Make%20a%20OR%20b%20Equal%20to%20c.md) |

---

## 15. Languages (45 Technical Guides: 30 Canonical Concepts + 15 Interview Cheatsheets) {#15-languages}

> Comprehensive, textbook-grade technical reference guides for Python, Java, and C++ based on canonical literature (*Fluent Python*, *Learning Python*, *Effective Java*, *OCP Java SE*, *Bjarne Stroustrup*, and *Effective Modern C++*).  
> 👉 [**Read Master Overview & Comparative Reference**](15.%20Languages/README.md)

### 📚 Part I: The Canonical Concepts Library (30 In-Depth Chapters)

#### 🐍 Python Concepts (*Fluent Python* & *Learning Python*)
| # | Concept Chapter Title | Core Theoretical Focus & Runtime Mechanics | Link |
|:---:|:---|:---|:---:|
| **01** | Python Data Model & Special Methods | The Python Data Model as an API; CPython C-slots (`tp_as_sequence`); French Deck. | [Read Chapter](15.%20Languages/Python/Concepts/01.%20Python%20Data%20Model%20&%20Special%20%28Dunder%29%20Methods.md) |
| **02** | Advanced Sequences, Slicing & Memory Views | Container vs Flat sequences; zero-copy `memoryview`; `array.array`; mutable tuple puzzle. | [Read Chapter](15.%20Languages/Python/Concepts/02.%20Advanced%20Sequences,%20Slicing%20&%20Memory%20Views.md) |
| **03** | Dictionaries, Sets & Hash Table Internals | Raymond Hettinger's compact hash table; pseudo-random perturbation probing; `__missing__`. | [Read Chapter](15.%20Languages/Python/Concepts/03.%20Dictionaries,%20Sets%20&%20Hash%20Table%20Internals.md) |
| **04** | Unicode, Bytes & Text Representation | PEP 393 flexible strings; the "Unicode Sandwich" model; NFC/NFD normalization; `struct`. | [Read Chapter](15.%20Languages/Python/Concepts/04.%20Unicode,%20Bytes%20&%20Text%20Representation.md) |
| **05** | First-Class Functions, Closures & Functional | First-class functions; closure `cell` objects on the heap; `nonlocal`; `operator` module. | [Read Chapter](15.%20Languages/Python/Concepts/05.%20First-Class%20Functions,%20Closures%20&%20Functional%20Idioms.md) |
| **06** | Decorators, Wrappers & Dynamic Scope | Import-time execution; `functools.wraps` metadata preservation; parameterized factories. | [Read Chapter](15.%20Languages/Python/Concepts/06.%20Decorators,%20Wrappers%20&%20Dynamic%20Scope.md) |
| **07** | Object References, Mutability & Descriptors | Variables as labels; weak references; the Descriptor Protocol; `__slots__` RAM optimization. | [Read Chapter](15.%20Languages/Python/Concepts/07.%20Object%20References,%20Mutability%20&%20Descriptors.md) |
| **08** | Iterators, Generators & Coroutines | Iterable vs Iterator distinction; generator frame suspension (`gi_frame`); `yield from`. | [Read Chapter](15.%20Languages/Python/Concepts/08.%20Iterators,%20Generators%20&%20Coroutines.md) |
| **09** | Context Managers & Resource Lifecycles | Deterministic cleanup; exception suppression in `__exit__`; `@contextlib.contextmanager`. | [Read Chapter](15.%20Languages/Python/Concepts/09.%20Context%20Managers%20&%20Resource%20Lifecycles.md) |
| **10** | Concurrency, Asyncio & Metaprogramming | The GIL reality; `asyncio.TaskGroup` structured concurrency; `type` metaclass; `__init_subclass__`. | [Read Chapter](15.%20Languages/Python/Concepts/10.%20Concurrency,%20Asyncio%20&%20Metaprogramming.md) |

#### ☕ Java Concepts (*OCP Java SE* & *Effective Java*)
| # | Concept Chapter Title | Core Theoretical Focus & Runtime Mechanics | Link |
|:---:|:---|:---|:---:|
| **01** | Type System, Primitives & Object References | Primitive stack storage vs heap wrapper overhead; IntegerCache; `var` LVTI; pattern matching. | [Read Chapter](15.%20Languages/Java/Concepts/01.%20Type%20System,%20Primitives%20&%20Object%20References.md) |
| **02** | OOP Design, Records & Sealed Classes | Class initialization sequence; Records (JEP 395); Sealed classes (JEP 409); Item 18. | [Read Chapter](15.%20Languages/Java/Concepts/02.%20OOP%20Design,%20Records%20&%20Sealed%20Classes.md) |
| **03** | Nested Classes, Lambdas & Functional Interfaces | Static vs non-static inner classes; `invokedynamic` bytecode; method references; `java.util.function`. | [Read Chapter](15.%20Languages/Java/Concepts/03.%20Nested%20Classes,%20Lambdas%20&%20Functional%20Interfaces.md) |
| **04** | Generics, Type Erasure & Wildcards (PECS) | Type erasure; synthetic bridge methods; array covariance vs generics invariance; PECS (Item 31). | [Read Chapter](15.%20Languages/Java/Concepts/04.%20Generics,%20Type%20Erasure%20&%20Wildcards%20%28PECS%29.md) |
| **05** | Collections Framework & Custom Comparators | `equals()` and `hashCode()` contract (Items 10-11); `HashMap` treeification; fluent comparators. | [Read Chapter](15.%20Languages/Java/Concepts/05.%20Collections%20Framework%20&%20Custom%20Comparators.md) |
| **06** | Streams API, Collectors & Parallel Processing | Declarative stream pipelines; lazy evaluation; multi-level grouping collectors; ForkJoinPool (Item 48). | [Read Chapter](15.%20Languages/Java/Concepts/06.%20Streams%20API,%20Collectors%20&%20Parallel%20Processing.md) |
| **07** | Exception Handling, Assertions & Resource Safety | Checked vs unchecked exceptions; `try-with-resources` & suppressed exceptions; failure atomicity. | [Read Chapter](15.%20Languages/Java/Concepts/07.%20Exception%20Handling,%20Assertions%20&%20Resource%20Safety.md) |
| **08** | Java Module System (JPMS) & ClassLoaders | Project Jigsaw; `module-info.java` directives; ClassLoader Parent-Delegation model; split packages. | [Read Chapter](15.%20Languages/Java/Concepts/08.%20Java%20Module%20System%20%28JPMS%29%20&%20ClassLoaders.md) |
| **09** | Concurrency, Locks & Virtual Threads | Virtual Threads (JEP 444); carrier unmounting; `ReentrantLock`; CAS atomics; pinning trap. | [Read Chapter](15.%20Languages/Java/Concepts/09.%20Concurrency,%20Locks%20&%20Virtual%20Threads%20%28Project%20Loom%29.md) |
| **10** | JVM Architecture, Garbage Collectors & JMM | Tiered C1/C2 JIT; escape analysis; G1 and ZGC algorithms; JMM Happens-Before; Double-Checked Locking. | [Read Chapter](15.%20Languages/Java/Concepts/10.%20JVM%20Architecture,%20Garbage%20Collectors%20&%20JMM.md) |

#### ⚡ C++ Concepts (*Bjarne Stroustrup* & *Scott Meyers*)
| # | Concept Chapter Title | Core Theoretical Focus & Runtime Mechanics | Link |
|:---:|:---|:---|:---:|
| **01** | Type System, Object Model & Values | The Zero-Overhead Principle; object alignment & padding; value categories; `std::bit_cast`. | [Read Chapter](15.%20Languages/C++/Concepts/01.%20Type%20System,%20Object%20Model%20&%20Values.md) |
| **02** | Memory Management, Lifecycles & RAII | RAII invariant; `std::unique_ptr` exclusive ownership; `std::shared_ptr` control blocks; `weak_ptr`. | [Read Chapter](15.%20Languages/C++/Concepts/02.%20Memory%20Management,%20Lifecycles%20&%20RAII.md) |
| **03** | Move Semantics & Perfect Forwarding | `std::move` unconditional cast; move constructors (`noexcept`); forwarding references; collapsing. | [Read Chapter](15.%20Languages/C++/Concepts/03.%20Move%20Semantics%20&%20Perfect%20Forwarding.md) |
| **04** | Classes, Inheritance & Object-Oriented Design | Virtual tables (`vtable`) & `vptr` dynamic dispatch; Rule of 0/3/5; `override`; diamond virtual base. | [Read Chapter](15.%20Languages/C++/Concepts/04.%20Classes,%20Inheritance%20&%20Object-Oriented%20Design.md) |
| **05** | Generic Programming, Templates & Concepts | Compile-time static polymorphism; fold expressions; SFINAE vs modern C++20 Concepts. | [Read Chapter](15.%20Languages/C++/Concepts/05.%20Generic%20Programming,%20Templates%20&%20Concepts.md) |
| **06** | Compile-Time Metaprogramming & Constexpr | `constexpr` vs `consteval` (immediate functions) vs `constinit`; `if constexpr`; LUTs. | [Read Chapter](15.%20Languages/C++/Concepts/06.%20Compile-Time%20Metaprogramming%20&%20Constexpr.md) |
| **07** | Standard Template Library (STL) Architecture | Stepanov's orthogonal design; iterator categories; C++20 Ranges and Views; erase-remove idiom. | [Read Chapter](15.%20Languages/C++/Concepts/07.%20Standard%20Template%20Library%20%28STL%29%20Architecture.md) |
| **08** | Concurrency, Threading & Memory Model | C++11 Memory Model; data races as UB; `std::jthread` RAII auto-joining; Acquire-Release; `volatile` myth. | [Read Chapter](15.%20Languages/C++/Concepts/08.%20Concurrency,%20Threading%20&%20Memory%20Model.md) |
| **09** | Error Handling & Exception Safety Guarantees | Sutter's 4 exception safety tiers; Copy-and-Swap idiom; `noexcept` performance; `std::expected`. | [Read Chapter](15.%20Languages/C++/Concepts/09.%20Error%20Handling%20&%20Exception%20Safety%20Guarantees.md) |
| **10** | Modern C++ Idioms, Patterns & Undefined Behavior | The Pimpl Idiom & destructor trap; CRTP compile-time polymorphism; Type Erasure; Top 5 UB traps. | [Read Chapter](15.%20Languages/C++/Concepts/10.%20Modern%20C++%20Idioms,%20Patterns%20&%20Undefined%20Behavior.md) |

---

### ⚡ Part II: Interview Cheatsheets & Algorithmic Boilerplates (15 Guides)

| Language | 01. Runtime Internals | 02. Collections Deep-Dive | 03. Interview Gotchas | 04. High-Performance Tricks | 05. LeetCode Templates |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Python** | [Read](15.%20Languages/Python/01.%20Runtime%20Internals%20&%20Memory%20Model.md) | [Read](15.%20Languages/Python/02.%20Built-in%20Data%20Structures%20&%20Collections.md) | [Read](15.%20Languages/Python/03.%20Interview%20Gotchas%20&%20Common%20Pitfalls.md) | [Read](15.%20Languages/Python/04.%20High-Performance%20Tricks%20&%20Idioms.md) | [Read](15.%20Languages/Python/05.%20LeetCode%20Coding%20Cheatsheet%20&%20Templates.md) |
| **Java** | [Read](15.%20Languages/Java/01.%20JVM%20Architecture%20&%20Memory%20Management.md) | [Read](15.%20Languages/Java/02.%20Java%20Collections%20Framework%20Deep-Dive.md) | [Read](15.%20Languages/Java/03.%20Interview%20Gotchas%20&%20Common%20Pitfalls.md) | [Read](15.%20Languages/Java/04.%20High-Performance%20Tricks%20&%20Idioms.md) | [Read](15.%20Languages/Java/05.%20LeetCode%20Coding%20Cheatsheet%20&%20Templates.md) |
| **C++** | [Read](15.%20Languages/C++/01.%20Memory%20Layout,%20RAII%20&%20Modern%20Semantics.md) | [Read](15.%20Languages/C++/02.%20STL%20Containers%20&%20Under-the-Hood.md) | [Read](15.%20Languages/C++/03.%20Interview%20Gotchas%20&%20Common%20Pitfalls.md) | [Read](15.%20Languages/C++/04.%20High-Performance%20Tricks%20&%20STL%20Idioms.md) | [Read](15.%20Languages/C++/05.%20LeetCode%20Coding%20Cheatsheet%20&%20Templates.md) |

---

## 16. Advanced Data Structures (5 Guides + 8 Problems) {#16-advanced-data-structures}

> Dynamic range queries, lazy propagation, self-balancing BSTs, suffix arrays & Kasai's LCP, static $O(1)$ RMQ, and advanced Disjoint Set Union.  
> 👉 [**Read Chapter 16 Pattern Guide**](16.%20Advanced%20Data%20Structures/pattern.md)

### 📘 Concept Deep-Dive Guides (5 Guides)

| # | Data Structure Guide | Core Capabilities & Complexity | Link |
|:---:|:---|:---|:---:|
| **01** | Fenwick Tree (Binary Indexed Tree) | $O(\log N)$ point update & prefix sums, coordinate compression, inversion counting. | [Read Guide](16.%20Advanced%20Data%20Structures/01.%20Fenwick%20Tree%20%28Binary%20Indexed%20Tree%29.md) |
| **02** | Segment Tree & Lazy Propagation | $O(\log N)$ range updates (`add`/`assign`) & arbitrary monoid queries; iterative & dynamic trees. | [Read Guide](16.%20Advanced%20Data%20Structures/02.%20Segment%20Tree%20%26%20Lazy%20Propagation.md) |
| **03** | Self-Balancing BSTs (Red-Black Tree & AVL) | Rotations, invariants, `floor`/`ceiling`, `TreeMap`, `std::set`, order-statistic queries. | [Read Guide](16.%20Advanced%20Data%20Structures/03.%20Self-Balancing%20BSTs%20%28Red-Black%20Tree%20%26%20AVL%29.md) |
| **04** | Suffix Array, LCP & Suffix Tree | Prefix doubling, Kasai's $O(N)$ LCP, distinct substrings, Ukkonen's Suffix Tree concepts. | [Read Guide](16.%20Advanced%20Data%20Structures/04.%20Suffix%20Array%2C%20LCP%20%26%20Suffix%20Tree.md) |
| **05** | Sparse Table & Advanced Union-Find (DSU) | $O(1)$ static RMQ, weighted/potential DSU, and rollback DSU for offline connectivity. | [Read Guide](16.%20Advanced%20Data%20Structures/05.%20Sparse%20Table%20%26%20Advanced%20Union-Find%20%28DSU%29.md) |

### 🧩 Solved Problems (8 Problems)

| LeetCode # | Problem Title | Difficulty | Target Companies | Solution Note |
|:---:|:---|:---:|:---|:---|
| **LC 307** | Range Sum Query - Mutable | `Medium` | `Google, Amazon, Meta, Bloomberg` | [LeetCode 307 - Range Sum Query - Mutable](16.%20Advanced%20Data%20Structures/LeetCode%20307%20-%20Range%20Sum%20Query%20-%20Mutable.md) |
| **LC 315** | Count of Smaller Numbers After Self | `Hard` | `Google, Amazon, Meta, Bloomberg` | [LeetCode 315 - Count of Smaller Numbers After Self](16.%20Advanced%20Data%20Structures/LeetCode%20315%20-%20Count%20of%20Smaller%20Numbers%20After%20Self.md) |
| **LC 352** | Data Stream as Disjoint Intervals | `Hard` | `Google, Meta, Amazon, LinkedIn` | [LeetCode 352 - Data Stream as Disjoint Intervals](16.%20Advanced%20Data%20Structures/LeetCode%20352%20-%20Data%20Stream%20as%20Disjoint%20Intervals.md) |
| **LC 480** | Sliding Window Median | `Hard` | `Google, Meta, Amazon, Bloomberg` | [LeetCode 480 - Sliding Window Median](16.%20Advanced%20Data%20Structures/LeetCode%20480%20-%20Sliding%20Window%20Median.md) |
| **LC 699** | Falling Squares | `Hard` | `Google, Uber, Square` | [LeetCode 699 - Falling Squares](16.%20Advanced%20Data%20Structures/LeetCode%20699%20-%20Falling%20Squares.md) |
| **LC 715** | Range Module | `Hard` | `Google, Meta, Bloomberg` | [LeetCode 715 - Range Module](16.%20Advanced%20Data%20Structures/LeetCode%20715%20-%20Range%20Module.md) |
| **LC 721** | Accounts Merge | `Medium` | `Meta, Google, Amazon, Microsoft` | [LeetCode 721 - Accounts Merge](16.%20Advanced%20Data%20Structures/LeetCode%20721%20-%20Accounts%20Merge.md) |
| **LC 1044** | Longest Duplicate Substring | `Hard` | `Amazon, Google, Meta` | [LeetCode 1044 - Longest Duplicate Substring](16.%20Advanced%20Data%20Structures/LeetCode%201044%20-%20Longest%20Duplicate%20Substring.md) |

---


