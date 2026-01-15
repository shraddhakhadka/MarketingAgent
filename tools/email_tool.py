"""
Email Generation Tool - Create personalized marketing email content
"""
from typing import Any, Dict, List, Optional
from datetime import datetime
from openai import OpenAI

from .base_tool import BaseTool, ToolResult
import config


class EmailGenerationTool(BaseTool):
    """Tool for generating personalized marketing email content"""

    def __init__(self):
        super().__init__(
            name="generate_email",
            description="Generate personalized marketing email content for campaigns"
        )
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)

    def _generate_email_with_llm(
        self,
        purpose: str,
        segment: str,
        offer: Optional[str] = None,
        brand_name: str = "Our Company",
        brand_tone: str = "professional yet friendly",
        personalization_fields: Optional[List[str]] = None,
        cta_text: Optional[str] = None
    ) -> Dict[str, str]:
        """Generate email content using LLM"""

        personalization_context = ""
        if personalization_fields:
            field_placeholders = ", ".join([f"{{{{{f}}}}}" for f in personalization_fields])
            personalization_context = f"""
Use these personalization placeholders where appropriate: {field_placeholders}
For example: "Hi {{{{first_name}}}}, we noticed..."
"""

        offer_context = f"\nOffer to include: {offer}" if offer else ""
        cta_context = f"\nCall-to-action button text: {cta_text}" if cta_text else ""

        prompt = f"""You are an expert email copywriter. Create a marketing email.

Email Parameters:
- Purpose: {purpose}
- Target Segment: {segment}
- Brand Name: {brand_name}
- Brand Tone: {brand_tone}
{offer_context}
{cta_context}
{personalization_context}

Generate the email with these sections:

1. SUBJECT_LINE: A compelling subject line (under 50 characters)
2. PREVIEW_TEXT: Preview text for inbox (under 90 characters)
3. HEADLINE: Main headline in the email body
4. BODY: The main email content (2-3 paragraphs, conversational)
5. CTA: Call-to-action text (if not specified above)
6. FOOTER: Brief footer message

Guidelines:
- Be concise and value-focused
- Lead with benefits, not features
- Create urgency without being pushy
- Include personalization naturally
- Make the CTA clear and compelling

Format your response exactly as:
SUBJECT_LINE: [subject]
PREVIEW_TEXT: [preview]
HEADLINE: [headline]
BODY: [body content]
CTA: [call-to-action]
FOOTER: [footer]
"""

        response = self.client.responses.create(
            model=config.OPENAI_MODEL,
            input=prompt
        )

        content = response.output_text

        # Parse the response
        sections = {
            'subject_line': '',
            'preview_text': '',
            'headline': '',
            'body': '',
            'cta': '',
            'footer': ''
        }

        current_section = None
        current_content = []

        for line in content.split('\n'):
            line_upper = line.upper().strip()

            if line_upper.startswith('SUBJECT_LINE:') or line_upper.startswith('SUBJECT LINE:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'subject_line'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
            elif line_upper.startswith('PREVIEW_TEXT:') or line_upper.startswith('PREVIEW TEXT:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'preview_text'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
            elif line_upper.startswith('HEADLINE:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'headline'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
            elif line_upper.startswith('BODY:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'body'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
            elif line_upper.startswith('CTA:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'cta'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
            elif line_upper.startswith('FOOTER:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'footer'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
            elif current_section:
                current_content.append(line)

        # Don't forget the last section
        if current_section:
            sections[current_section] = '\n'.join(current_content).strip()

        return sections

    def _generate_variants(
        self,
        base_email: Dict[str, str],
        num_variants: int = 2
    ) -> List[Dict[str, str]]:
        """Generate A/B test variants of the email"""

        prompt = f"""Create {num_variants} alternative versions of this email for A/B testing.

Original Email:
- Subject: {base_email['subject_line']}
- Headline: {base_email['headline']}
- CTA: {base_email['cta']}

For each variant, provide alternative:
1. SUBJECT_LINE
2. HEADLINE
3. CTA

Make each variant distinctly different in approach:
- Variant A: More urgency-focused
- Variant B: More benefit-focused
{f'- Variant C: More curiosity-focused' if num_variants > 2 else ''}

Format as:
VARIANT_A:
SUBJECT_LINE: [subject]
HEADLINE: [headline]
CTA: [cta]

VARIANT_B:
...
"""

        response = self.client.responses.create(
            model=config.OPENAI_MODEL,
            input=prompt
        )

        content = response.output_text
        variants = []

        # Parse variants (simplified parsing)
        variant_texts = content.split('VARIANT_')
        for vtext in variant_texts[1:]:  # Skip first empty split
            variant = {
                'subject_line': '',
                'headline': '',
                'cta': '',
                'body': base_email['body'],
                'preview_text': base_email['preview_text'],
                'footer': base_email['footer']
            }
            for line in vtext.split('\n'):
                if 'SUBJECT_LINE:' in line.upper():
                    variant['subject_line'] = line.split(':', 1)[1].strip()
                elif 'HEADLINE:' in line.upper():
                    variant['headline'] = line.split(':', 1)[1].strip()
                elif 'CTA:' in line.upper():
                    variant['cta'] = line.split(':', 1)[1].strip()

            if variant['subject_line']:  # Only add if parsed successfully
                variants.append(variant)

        return variants[:num_variants]

    def execute(
        self,
        purpose: str,
        segment: str,
        offer: Optional[str] = None,
        brand_name: str = "Our Company",
        brand_tone: str = "professional yet friendly",
        personalization_fields: Optional[List[str]] = None,
        cta_text: Optional[str] = None,
        generate_variants: bool = False,
        num_variants: int = 2
    ) -> ToolResult:
        """
        Generate marketing email content

        Args:
            purpose: Email purpose (welcome, retention, reactivation, promotion, etc.)
            segment: Target customer segment
            offer: Specific offer to include
            brand_name: Company/brand name
            brand_tone: Tone of voice description
            personalization_fields: List of personalization field names
            cta_text: Specific CTA button text
            generate_variants: Whether to generate A/B test variants
            num_variants: Number of variants to generate (if enabled)

        Returns:
            ToolResult with email content
        """
        try:
            # Generate main email
            email = self._generate_email_with_llm(
                purpose=purpose,
                segment=segment,
                offer=offer,
                brand_name=brand_name,
                brand_tone=brand_tone,
                personalization_fields=personalization_fields,
                cta_text=cta_text
            )

            # Generate variants if requested
            variants = []
            if generate_variants:
                variants = self._generate_variants(email, num_variants)

            # Format HTML preview
            html_preview = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{email['subject_line']}</title>
</head>
<body style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto; padding: 20px;">
    <h1 style="color: #333;">{email['headline']}</h1>
    <div style="line-height: 1.6; color: #555;">
        {email['body'].replace(chr(10), '<br>')}
    </div>
    <div style="margin: 30px 0;">
        <a href="#" style="background-color: #007bff; color: white; padding: 12px 24px; text-decoration: none; border-radius: 4px;">
            {email['cta']}
        </a>
    </div>
    <hr style="border: none; border-top: 1px solid #eee; margin: 20px 0;">
    <p style="font-size: 12px; color: #999;">
        {email['footer']}
    </p>
</body>
</html>
"""

            message = (
                f"Email generated for {segment} segment. "
                f"Purpose: {purpose}. "
                f"Subject: '{email['subject_line']}'"
            )
            if variants:
                message += f" Plus {len(variants)} A/B test variants."

            return ToolResult(
                success=True,
                data={
                    'email': email,
                    'variants': variants,
                    'html_preview': html_preview,
                    'parameters': {
                        'purpose': purpose,
                        'segment': segment,
                        'offer': offer,
                        'brand_name': brand_name
                    }
                },
                message=message,
                metadata={
                    'subject_length': len(email['subject_line']),
                    'has_variants': len(variants) > 0,
                    'generated_at': datetime.now().isoformat()
                }
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                message=f"Email generation failed: {str(e)}"
            )

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "purpose": {
                    "type": "string",
                    "description": "Email purpose (welcome, retention, reactivation, promotion)"
                },
                "segment": {
                    "type": "string",
                    "description": "Target customer segment"
                },
                "offer": {
                    "type": "string",
                    "description": "Specific offer to include in the email"
                },
                "brand_name": {
                    "type": "string",
                    "description": "Company/brand name",
                    "default": "Our Company"
                },
                "brand_tone": {
                    "type": "string",
                    "description": "Brand tone of voice",
                    "default": "professional yet friendly"
                },
                "personalization_fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of personalization field names"
                },
                "cta_text": {
                    "type": "string",
                    "description": "Specific call-to-action button text"
                },
                "generate_variants": {
                    "type": "boolean",
                    "description": "Generate A/B test variants",
                    "default": False
                },
                "num_variants": {
                    "type": "integer",
                    "description": "Number of variants to generate",
                    "default": 2
                }
            },
            "required": ["purpose", "segment"]
        }
