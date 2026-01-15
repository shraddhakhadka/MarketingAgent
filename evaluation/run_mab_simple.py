# -*- coding: utf-8 -*-
"""
Simple MAB Benchmark Runner with encoding fixes
"""
import sys
import os
import time
import json
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Force UTF-8
os.environ['PYTHONIOENCODING'] = 'utf-8'

from agent.react_agent import MarketingAgent


def sanitize_text(text):
    """Remove problematic unicode characters"""
    if not text:
        return text
    # Replace common problematic chars
    replacements = {
        '\u2011': '-',  # non-breaking hyphen
        '\u2013': '-',  # en dash
        '\u2014': '--', # em dash
        '\u2018': "'",  # left single quote
        '\u2019': "'",  # right single quote
        '\u201c': '"',  # left double quote
        '\u201d': '"',  # right double quote
        '\u2265': '>=', # greater than or equal
        '\u2264': '<=', # less than or equal
        '\u2022': '*',  # bullet
        '\u2026': '...', # ellipsis
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def run_benchmark():
    print('=' * 60)
    print('MAB BENCHMARK')
    print('=' * 60)

    # Initialize agent
    agent = MarketingAgent()
    agent.max_iterations = 15

    # Full 15 MAB tasks
    tasks = [
        # Customer Analytics (5 tasks)
        ('CA-001', 'customer_analytics', 'easy',
         'Segment customers using RFM analysis and show segment distribution.'),
        ('CA-002', 'customer_analytics', 'easy',
         'Identify the top 10% of customers by revenue and analyze their common characteristics.'),
        ('CA-003', 'customer_analytics', 'medium',
         'Analyze purchase patterns to identify seasonal trends and recommend optimal campaign timing.'),
        ('CA-004', 'customer_analytics', 'medium',
         'Estimate customer lifetime value for different segments and identify which segments to prioritize for retention.'),
        ('CA-005', 'customer_analytics', 'hard',
         'Analyze how customers migrate between RFM segments over time and identify factors that predict positive migration.'),

        # Churn Prevention (4 tasks)
        ('CP-001', 'churn_prevention', 'easy',
         'Identify customers at high risk of churning and provide a list of the top 50 highest-risk customers.'),
        ('CP-002', 'churn_prevention', 'medium',
         'Identify high-value customers at risk of churning and design a retention campaign for them.'),
        ('CP-003', 'churn_prevention', 'medium',
         'Analyze the key factors contributing to customer churn and provide actionable recommendations.'),
        ('CP-004', 'churn_prevention', 'hard',
         'Create personalized retention strategies for the top 5 at-risk customers based on their individual characteristics.'),

        # Campaign Design (4 tasks)
        ('CD-001', 'campaign_design', 'easy',
         'Design a re-engagement campaign targeting customers who have not purchased in the last 90 days.'),
        ('CD-002', 'campaign_design', 'medium',
         'Design a loyalty program launch campaign targeting Champion customers with exclusive benefits.'),
        ('CD-003', 'campaign_design', 'medium',
         'Create a win-back campaign for churned customers with personalized offers based on purchase history.'),
        ('CD-004', 'campaign_design', 'hard',
         'Design a complete campaign suite with different strategies for Champions, At-Risk, and Hibernating customers.'),

        # Budget Optimization (2 tasks)
        ('BO-001', 'budget_optimization', 'medium',
         'Allocate a $10,000 marketing budget across customer segments to maximize expected return.'),
        ('BO-002', 'budget_optimization', 'hard',
         'Allocate a $50,000 budget with constraints: min $5,000 per segment, max 30% to any single segment, prioritize retention.'),
    ]

    results = []

    for task_id, category, difficulty, objective in tasks:
        print(f'\n--- {task_id} ({difficulty}) ---')
        print(f'Task: {objective[:50]}...')

        start = time.time()
        try:
            result = agent.run(objective)
            latency = time.time() - start

            tools = []
            for s in result.get('trace', []):
                if s.get('action'):
                    tools.append(s['action'])

            success = result.get('success', False)
            steps = result.get('steps', 0)

            results.append({
                'task_id': task_id,
                'category': category,
                'difficulty': difficulty,
                'success': success,
                'steps': steps,
                'latency': round(latency, 1),
                'tools': tools
            })

            status = 'PASS' if success else 'FAIL'
            print(f'Result: {status}')
            print(f'Steps: {steps} | Time: {latency:.1f}s')
            print(f'Tools: {tools}')

        except Exception as e:
            latency = time.time() - start
            err_msg = sanitize_text(str(e))[:100]
            print(f'ERROR: {err_msg}')
            results.append({
                'task_id': task_id,
                'category': category,
                'difficulty': difficulty,
                'success': False,
                'steps': 0,
                'latency': round(latency, 1),
                'error': err_msg
            })

    # Summary
    print('\n' + '=' * 60)
    print('BENCHMARK SUMMARY')
    print('=' * 60)

    successful = sum(1 for r in results if r['success'])
    total = len(results)
    print(f'Completion Rate: {successful}/{total} ({successful/total*100:.0f}%)')

    # By difficulty
    for diff in ['easy', 'medium', 'hard']:
        diff_results = [r for r in results if r['difficulty'] == diff]
        if diff_results:
            diff_success = sum(1 for r in diff_results if r['success'])
            print(f'  {diff.capitalize()}: {diff_success}/{len(diff_results)}')

    # Efficiency metrics
    success_results = [r for r in results if r['success']]
    if success_results:
        avg_steps = sum(r['steps'] for r in success_results) / len(success_results)
        avg_latency = sum(r['latency'] for r in success_results) / len(success_results)
        print(f'\nAverage Steps: {avg_steps:.1f}')
        print(f'Average Latency: {avg_latency:.1f}s')
        print(f'Per-Step Latency: {avg_latency/avg_steps:.1f}s')

    # Save results
    output_dir = Path(__file__).parent / 'evaluation_results'
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / 'mab_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=True)

    print(f'\nResults saved to: {output_file}')

    return results


if __name__ == '__main__':
    run_benchmark()
