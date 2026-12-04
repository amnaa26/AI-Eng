# Part C follow-up: whole-file vs section context (model: qwen3:1.7b)

## Is there anything vegan I can eat?

*Correct answer from the documents:* Yes: roasted vegetable & hummus sandwich, mushroom toast without butter, rice porridge, yuzu soda (allergens.txt)

**A) whole files: search(top_k=5)**: 7662 chars of context, answered in 48s

> The reference material does not clearly contain the answer. What related information IS available:  
> - "Fully plant based at the moment: the roasted vegetable and hummus sandwich, the mushroom toast if we leave off the butter, the rice porridge, and the yuzu soda." (source: faq.txt)  
> 
> Therefore, the answer is:  
> **No, there is nothing vegan available**.  
> (source: faq.txt)

**B) sections: search_sections(top_k=3)**: 1197 chars of context, answered in 11s

> Yes, the Wandering Kettle offers a vegan menu. The roasted vegetable and hummus sandwich, the mushroom toast (if the butter is omitted), the rice porridge, and the yuzu soda are all fully plant-based. These items are listed as "WITHOUT ANIMAL PRODUCTS" in the allergens.txt file.
> 
> (source: allergens.txt)

## Can I work on my laptop there on a Friday evening?

*Correct answer from the documents:* Only before 6pm: after six on Friday/Saturday laptops are put away (faq.txt)

**A) whole files: search(top_k=5)**: 7481 chars of context, answered in 44s

> Yes, on most days. We ask for one order every ninety minutes, and we ask you to move to a smaller table if the room fills up. On Friday and Saturday after six in the evening we put the laptops away and the room becomes a place for conversation instead. (source: faq.txt)

**B) sections: search_sections(top_k=3)**: 1083 chars of context, answered in 10s

> Yes, you can work on your laptop there on a Friday evening. (source: faq.txt) 
> 
> Additionally, it mentions that on Friday and Saturday after six in the evening, the laptops are put away, and the room becomes a place for conversation instead. (source: faq.txt)

## What time do you close on Saturday?

*Correct answer from the documents:* 22:00 (hours_access.txt)

**A) whole files: search(top_k=5)**: 7481 chars of context, answered in 49s

> The closing time on Saturday is specified in the hours_access.txt file. According to the passage:
> 
> "Saturday: 9:00 to 22:00"
> 
> Thus, the café closes at 22:00 (10:00 PM) on Saturday.
> 
> (source: hours_access.txt)

**B) sections: search_sections(top_k=3)**: 1343 chars of context, answered in 9s

> Saturday: 22:00 (source: hours_access.txt)

